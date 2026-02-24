#!/bin/bash

DEST="deer"
mkdir -p "$DEST"

# Build a "missing only" list
cut -d',' -f1 idaho_deer.csv | tail -n +2 \
  | sed 's/^"//; s/"$//' \
  | grep -E '^https://storage\.googleapis\.com/public-datasets-lila/idaho-camera-traps/public/' \
  | while IFS= read -r URL; do
      FN="${URL##*/}"               # basename: loc_0001_im_003833.jpg
      if [ ! -f "$DEST/$FN" ]; then
        echo "$URL"
      fi
    done > missing_urls.txt
wc -l missing_urls.txt
head -n 3 missing_urls.txt
TOTAL=$(wc -l < missing_urls.txt)

# pv -l -s "$TOTAL" missing_urls.txt \
#   | gcloud storage cp -I "$DEST/" --quiet --continue-on-error 2>/tmp/gcloud_errors.log


# TOTAL=$(($(wc -l < idaho_deer.csv) - 1))

cut -d',' -f1 missing_urls.txt | tail -n +2 \
  | sed 's|^https://storage.googleapis.com/public-datasets-lila/|gs://public-datasets-lila/|' \
  | pv -l -s $TOTAL \
  | gcloud storage cp -I deer/ --no-clobber --quiet 2>/tmp/gcloud_errors.log