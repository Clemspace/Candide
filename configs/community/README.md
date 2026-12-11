# Community period models

Historical language models are being trained for several languages and periods, each on
its own corpus and measured in its own way, so their results cannot be compared. This
folder collects models trained with this pipeline, described in the same terms.

To contribute, open a pull request adding `configs/community/<language>-<period>-<team>/` with:

1. **`config.yaml`**: the training configuration you used (paths may stay as placeholders).
2. **`datasheet.md`**: a description of your corpus, answering at least:
   - Which collections, and who assembled, edited and digitised them?
   - How is a document dated (edition, composition, catalogue), and what share is undated?
   - Which part was transcribed by hand and which recognised by OCR, with which engine?
   - What did the period and language policy exclude, and how many files?
   - What share was removed as near-duplicate, per sub-corpus, and what are the duplicates?
   - Which layers of the documents are not of the period (prefaces, notices, metadata)?
   - Can the corpus be shared? If not, who holds it?
3. **`measurements.json`**: the outputs of
   - `scripts/bpb_compare.py`: bits per byte on held-out text against at least one modern model;
   - `scripts/memorization_probe.py`: share reproduced by occurrence bucket, with a short
     description of what the reproduced passages are (not the passages themselves if your
     corpus is closed);
   - an overlap check between your corpus and every benchmark you report.

A model card on Hugging Face linking back here is welcome.
