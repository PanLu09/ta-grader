# Evaluation data: UNT Computer Science Short Answer Dataset v2.0

This folder holds the subset of the dataset that the grading assistant is evaluated on.

## Source
- Dataset: UNT Computer Science Short Answer Dataset, version 2.0 (April 2011), by Michael Mohler and Rada Mihalcea, University of North Texas.
- Download: http://web.eecs.umich.edu/~mihalcea/downloads/ShortAnswerGrading_v2.0.zip (listed on Rada Mihalcea's downloads page, https://web.eecs.umich.edu/~mihalcea/downloads.html, entry "Data for Automatic Short Answer Grading").
- The archive is checked against SHA-256 `5abee7ee804a2c5ae802b226230fb14c5bdb894f0f33bab6e20b4e7f1ed89247` (see `manifest.json`).
- The dataset README states: "For privacy reasons, no actual student identifiers are used in this corpus."

## License
The downloads page states that its data sets "are made available under the terms of GNU General Public License" and that "Both data and software are distributed without any warranty." The dataset's own README gives no other license. This subset is redistributed under the same terms.

## Citation
The dataset README asks users to cite:

```
@InProceedings{mohler2011learning,
  author    = {Michael Mohler and Razvan Bunescu and Rada Mihalcea},
  title     = {Learning to Grade Short Answer Questions using Semantic Similarity Measures and Dependency Graph Alignments},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies (ACL HLT 2011)},
  address   = {Portland, Oregon},
  year      = {2011}
}
```

## What is included
- `questions.json`: the 4 selected questions (1.1, 6.6, 8.7, 9.3) with the instructor answer.
- `answers.jsonl`: every student answer to those questions (109 in total), with the scores of both human graders (`human_grader1` is the course TA, `human_grader2` the second annotator) and their average, all on a 0-5 scale.
- `manifest.json`: source URL, checksum, selection and answer counts.

Selection: assignment questions only (exam answers were graded on a 0-10 scale before averaging), whose instructor answer has two or more separable key points, chosen among those with the widest spread of human scores.

Only change to the text: `<br>` tags are replaced by line breaks.

## Regenerate
```
uv run python -m grader.cli prepare-data
```
This downloads the original archive, checks the hash and rewrites the three files above.
