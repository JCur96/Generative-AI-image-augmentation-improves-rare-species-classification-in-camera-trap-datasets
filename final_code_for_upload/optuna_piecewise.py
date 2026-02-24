import tensorflow as tf
import os
import sys
import argparse
import logging
from tensorflow.keras.applications import InceptionV3, ResNet50V2, ResNet152V2, VGG19, InceptionResNetV2, ResNet101V2, EfficientNetV2S, EfficientNetV2M, ConvNeXtTiny
import optuna
from tqdm import trange, tqdm

# Argument parsing
parser = argparse.ArgumentParser(description="Optimisation test args")
parser.add_argument("-tnd", "--train_dir", type=str, required=True)
parser.add_argument("-ttd", "--test_dir", type=str, required=True)
parser.add_argument("-gpu", "--gpu", action="store_true")
parser.add_argument("-m", "--mode", type=str, default="full", choices=["model", "optimizer", "lr", "epoch", "full"], help="Which set of hyperparams to optimize")
parser.add_argument("-e", "--epochs", type=int, default=1, help="Number of epochs to train for")
parser.add_argument("-n", "--num_trials", type=int, default=10)
args = parser.parse_args()
# after each optimisation trial its worth plugging in the best values for the next paramter trial I think 

# Device configuration
if args.gpu:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"Memory growth config failed: {e}")
    device_context = tf.device("/GPU:0") if gpus else tf.device("/CPU:0")
else:
    print("GPU usage disabled by user, did you forget to set the -gpu flag?")
    device_context = tf.device("/CPU:0")

INPUT_SHAPE = (224, 224, 3)
CLASSES = len(next(os.walk(args.train_dir))[1])
# EPOCHS = 1

def create_epoch_params(trial):
    return {
        "epochs": trial.suggest_int("epochs", 1, 100, log=True),
    }

# Separated search spaces

def model_architecture_params(trial):
    params = {
        "backbone": trial.suggest_categorical("backbone", ['InceptionV3', 'ResNet50V2', 'ResNet152V2', 'VGG19', 'InceptionResNetV2']),
        "n_layers": trial.suggest_int("n_layers", 1, 3),
        "weight_decay": trial.suggest_float("weight_decay", 1e-10, 1e-3, log=True)
    }
    for i in range(params["n_layers"]):
        params[f"n_units_l{i}"] = trial.suggest_int(f"n_units_l{i}", 4, 128, log=True)
    return params

def optimizer_params(trial):
    params = {
        "optimizer": trial.suggest_categorical("optimizer", ["RMSprop", "Adam", "SGD"]),
    }
    if params["optimizer"] == "RMSprop":
        params.update({
            "rmsprop_weight_decay": trial.suggest_float("rmsprop_weight_decay", 0.85, 0.99),
            "rmsprop_momentum": trial.suggest_float("rmsprop_momentum", 1e-5, 1e-1, log=True)
        })
    elif params["optimizer"] == "SGD":
        params.update({
            "sgd_opt_momentum": trial.suggest_float("sgd_opt_momentum", 1e-5, 1e-1, log=True)
        })
    return params

def learning_rate_params(trial):
    return {
        "initial_lr": trial.suggest_float("initial_lr", 1e-6, 1e-1),
        "step_size": trial.suggest_int("step_size", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.1, 0.9)
    }

def create_model(trial, mode):

    if mode != "model":
        # params = {
        # "backbone": 'ResNet152V2',
        # "n_layers": 1,
        # "weight_decay": 0.0000020146664041646192,
        # "n_units_l0": 122
        # }
        # params = {
        # "backbone": 'ResNet50V2',
        # "n_layers": 1,
        # "weight_decay": 0.0007650438918298714,
        # "n_units_l0": 108
        # }
        # params = {
        #     "backbone": "ResNet152V2",
        #     "n_layers": 1,
        #     "weight_decay": 0.0006684067521277123,
        #     "n_units_l0": 53
        #     # "optimizer": SDG
        #     # "sgd_opt_momentum" : 0.0006702587734902229
        # }
        params = {
            "backbone" : "InceptionResNetV2",
            "n_layers" : 1,
            "weight_decay": 0.0,
            "n_units_l0": 256,
            "optimizer" : "RMSprop",
            #"momentum": 0.9,
            # "initial_lr": 0.0045

        }
        backbone = params["backbone"]
        # If not optimizing model architecture, use a fixed backbone
        # best was ResNet152V2 using Adam, weight decay of 0.0000020146664041646192, n_layer = 1 n_units_l0 = 122
        base_model = {
            "InceptionResNetV2": InceptionResNetV2,
        }[backbone](include_top=False, weights="imagenet", input_shape=INPUT_SHAPE)
    else: 
        params = model_architecture_params(trial)
        backbone = params["backbone"]
        base_model = {
            "InceptionV3": InceptionV3,
            "ResNet50V2": ResNet50V2,
            "ResNet152V2": ResNet152V2,
            "VGG19": VGG19,
            "InceptionResNetV2": InceptionResNetV2
        }[backbone](include_top=False, weights="imagenet", input_shape=INPUT_SHAPE)

    base_model.trainable = False
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    for i in range(params["n_layers"]):
        x = tf.keras.layers.Dense(
            params[f"n_units_l{i}"],
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(params["weight_decay"])
        )(x)
    outputs = tf.keras.layers.Dense(CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs=base_model.input, outputs=outputs)

def create_optimizer(trial, mode):
    if mode != "lr":
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=1e-3,
            decay_steps=10000,
            decay_rate=0.9,
            staircase=True
        )
        optimizer_params_dict = optimizer_params(trial)
        # optimizer_params_dict = {"optimizer" : "Adam"}
    else: 
        lr_params = learning_rate_params(trial)
        optimizer_params_dict = {"optimizer" : "Adam"}
        # optimizer_params_dict = optimizer_params(trial)
        
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=lr_params["initial_lr"],
            decay_steps=lr_params["step_size"],
            decay_rate=lr_params["gamma"],
            staircase=True
        )

    kwargs = {"learning_rate": lr_schedule}
    optimizer_params_dict = {"optimizer" : "Adam"}
    opt = optimizer_params_dict["optimizer"]
    if opt == "RMSprop":
        kwargs["momentum"] = optimizer_params_dict["rmsprop_momentum"]
    elif opt == "SGD":
        kwargs["momentum"] = optimizer_params_dict["sgd_opt_momentum"]

    # can now constrain to just Adam optimizer I feel
    # hard coding that here, remember to remove if want to explore that space again

    # opt = "Adam"

    return getattr(tf.keras.optimizers, opt)(**kwargs)

def learn(model, optimizer, dataset, mode="eval"):
    accuracy = tf.metrics.Accuracy("accuracy", dtype=tf.float32)
    for batch, (images, labels) in tqdm(zip(range(len(dataset)), dataset),total=len(dataset),desc=f"{mode.capitalize()} batches", leave=False):
        with tf.GradientTape() as tape:
            logits = model(images, training=(mode == "train"))
            loss_value = tf.reduce_mean(
                tf.keras.losses.categorical_crossentropy(y_true=labels, y_pred=logits, from_logits=False)
            )
        if mode == "train":
            grads = tape.gradient(loss_value, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
        else:
            # accuracy(tf.argmax(logits, axis=1, output_type=tf.int64), tf.cast(labels, tf.int64))
            accuracy(tf.argmax(labels, axis=1, output_type=tf.int64),tf.argmax(logits, axis=1, output_type=tf.int64))
    return accuracy if mode == "eval" else None

def data_setup():
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255, shear_range=0.2, horizontal_flip=True, brightness_range=[0.8, 1.2])
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    train_set = train_datagen.flow_from_directory(args.train_dir, target_size=(224, 224), batch_size=128, class_mode='categorical')
    test_set = test_datagen.flow_from_directory(args.test_dir, target_size=(224, 224), batch_size=128, class_mode='categorical')
    return train_set, test_set

def objective(trial, mode):
    train_ds, valid_ds = data_setup()

    if mode == "model":
        model = create_model(trial, mode)
        EPOCHS = args.epochs
        optimizer = create_optimizer(trial, mode)
        # optimizer = tf.keras.optimizers.Adam(1e-3)
        # set fixed optimizer, learning rate, and epochs
    elif mode == "optimizer":
        model = create_model(trial, mode)
        optimizer = create_optimizer(trial, mode)
        EPOCHS = args.epochs
        # set fixed model, learning rate and epochs
    elif mode == "lr":
        model = create_model(trial, mode)
        optimizer = create_optimizer(trial, mode)
        EPOCHS = args.epochs
    elif mode == "epoch":
        model = create_model(trial, mode)
        epochs_params = create_epoch_params(trial)
        EPOCHS = epochs_params.get("epochs")
        optimizer = create_optimizer(trial, mode)
    else: # full 
        model = create_model(trial, mode = "model")
        optimizer = create_optimizer(trial, mode = "lr")
        EPOCHS = create_epoch_params(trial)    
        
    with device_context:
        for epoch in trange(EPOCHS, desc="Training Epochs", position=0, leave=True):
            learn(model, optimizer, train_ds, "train")
            accuracy = learn(model, optimizer, valid_ds, "eval")
            current_score = accuracy.result().numpy()
            trial.report(current_score, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return current_score

if __name__ == "__main__":
    optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
    study_name = f"syn_cnn_opt_{args.mode}"
    # shouldn't have used the study name here, should be fixed between studies so we can explore all params on one dashboard I think
    # will use the lr one as that will have ~1000 trials at the end of the day 
    s_name = 'synth_trans_val'
    storage_name = f"sqlite:///{s_name}.db"
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage_name,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1)
    )
    study.optimize(lambda trial: objective(trial, args.mode), n_trials=args.num_trials)

    print("Number of finished trials: ", len(study.trials))
    print("Best trial:")
    trial = study.best_trial
    print("  Value: ", trial.value)
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

# ToDo 
# make the --mode actually do something
# implement epoch as a hyperparameter
