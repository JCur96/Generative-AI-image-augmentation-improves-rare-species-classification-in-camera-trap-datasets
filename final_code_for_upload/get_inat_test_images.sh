#!/bin/sh
# North America place constraint
NA_PLACE="place_id=97394"
# bird 3
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_bird.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/bird \
  --param taxon_id=3 \
  --param quality_grade=research \
  --param $NA_PLACE
# bobcat 41976
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_bobcat.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/bobcat \
  --param taxon_id=41976 \
  --param quality_grade=research \
  --param $NA_PLACE
# cat 118552
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_cat.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/cat \
  --param taxon_id=118552 \
  --param quality_grade=research \
  --param $NA_PLACE
# coyote 42051
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_coyote.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/coyote \
  --param taxon_id=42051 \
  --param quality_grade=research \
  --param $NA_PLACE
# deer 42158
python3 inat_data_grabber.py --n 1000 \
 --meta csv \
 --out ../data/inat/test_data_trans_location/obs_deer.csv \
 --images --dest ../data/inat/test_data_trans_location/deer \
 --param taxon_id=42158 \
 --param quality_grade=research \
 --param $NA_PLACE
# dog 47144
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_dog.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/dog \
  --param taxon_id=47144 \
  --param quality_grade=research \
  --param $NA_PLACE
# opossum 42540
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_opossum.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/opossum \
  --param taxon_id=42540 \
  --param quality_grade=research \
  --param $NA_PLACE
# rabbit 43095
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_rabbit.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/rabbit \
  --param taxon_id=43095 \
  --param quality_grade=research \
  --param $NA_PLACE
# raccoon 41663
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_raccoon.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/raccoon \
  --param taxon_id=41663 \
  --param quality_grade=research \
  --param $NA_PLACE
# rodent 43698
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_rodent.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/rodent \
  --param taxon_id=43698 \
  --param quality_grade=research \
  --param $NA_PLACE
# skunk 846224
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_skunk.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/skunk \
  --param taxon_id=846224 \
  --param quality_grade=research \
  --param $NA_PLACE
# squirrel 45933
python3 inat_data_grabber.py \
  --n 1000 \
  --meta csv \
  --out ../data/inat/test_data_trans_location/obs_squirrel.csv \
  --images \
  --dest ../data/inat/test_data_trans_location/squirrel \
  --param taxon_id=45933 \
  --param quality_grade=research \
  --param $NA_PLACE
# python3 inat_data_grabber.py \
#   --n 1000 \
#   --meta csv \
#   --out ../data/inat/test_data_trans_location_fox_deer/obs_fox.csv \
#   --images \
#   --dest ../data/inat/test_data_trans_location_fox_deer/fox \
#   --param taxon_id=42076 \
#   --param quality_grade=research \
#   --param $NA_PLACE