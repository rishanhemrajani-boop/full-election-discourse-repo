# Data

`election_discourse_splits.csv` is the final 1,682-post dataset used in the experiments. It contains the following columns:

| Column | Description |
| --- | --- |
| `uid` | Project-local row identifier |
| `tweet_id` | Identifier from the source dataset |
| `date` | Post date |
| `period` | Original collection period label |
| `text_normalized` | Text with user names and links normalized as `<USER>` and `<URL>` |
| `label` | One of the four discourse labels documented in the root README |
| `label_confidence` | Quality-control confidence value |
| `needs_human_review` | Quality-control flag for rows requiring additional review |
| `split_time` | Chronological train/validation/test assignment |
| `split_random` | Stratified random-control train/validation/test assignment |

The chronological split contains 832 May--July training posts, 418 August validation posts, and 432 September--October test posts. The random-control column uses the same 832/418/432 sizes while mixing dates across partitions.

The confidence and review-status columns are intentionally preserved rather than removed: they document the data's annotation and quality-control history. Any use of the dataset should describe the labeling process and these fields accurately.

## Upstream source

Posts were sampled from the 2024 U.S. election X dataset released in the [x-24-us-election repository](https://github.com/sinking8/x-24-us-election). The upstream dataset is much larger and is not duplicated here. Please consult its repository and license before redistributing raw data.
