# data-processor: sample input -> output

## Input: a file on the library volume
```
data/raw/library/2023/02/IMG_0001.jpg
```
## Output: the photo row (Postgres)
```
-[ RECORD 1 ]---+--------------------------
id              | 060a6ad6201e
rel_path        | 2023/02/IMG_0001.jpg
taken_at        | 2023-02-05 18:43:37+00
taken_at_source | exif
place           | San Francisco, California
country         | United States
camera_make     | Hasselblad
camera_model    | L1D-20c
iso             | 100
f_number        | 5
exposure_time   | 0.005
focal_length    | 10.3
is_screenshot   | f
sharpness       | 102.92
brightness      | 0.46
aesthetic       | 4.845
quality         | 0.6392
phash           | 848379cc6c72379d
tags            | {skyscraper,fog,clouds}
tag_scores      | {0.4254,0.3982,0.0475}
dup_group_id    | 
event_id        | ev-dd0fd133bf3f
embedded_model  | ViT-B-32-quickgelu/openai

```
## Output: the vector (ChromaDB, first 8 of 512 dims) and its metadata
```
id 060a6ad6201e
embedding[:8] [0.0002, 0.0022, 0.0198, 0.0225, 0.0247, 0.0054, -0.0124, 0.0464]
metadata {'is_screenshot': False, 'month': 2, 'deleted': False, 'camera_model': 'L1D-20c', 'city': 'San Francisco', 'ts': 1675622617, 'place': 'San Francisco, California', 'year': 2023, 'dup_group': '', 'event_id': 'ev-dd0fd133bf3f', 'country': 'United States'}
```
## Output: ingest runs (evidence of data version + model)
```
 id |          started_at           |          finished_at          |  mode   | n_scanned | n_new | n_aliases | n_failed |        embed_model        |             data_version             
----+-------------------------------+-------------------------------+---------+-----------+-------+-----------+----------+---------------------------+--------------------------------------
  3 | 2026-10-19 05:37:12.825681+00 | 2026-10-19 05:37:13.264992+00 | initial |       961 |     0 |         0 |        0 | ViT-B-32-quickgelu/openai | 4d948211f55aa87e50df456f334db423.dir
  2 | 2026-10-19 04:09:44.352433+00 | 2026-10-19 04:09:45.108729+00 | initial |         2 |     1 |         1 |        0 | ViT-B-32-quickgelu/openai | 
  1 | 2026-10-19 04:06:26.293735+00 |                               | initial |         0 |     0 |         0 |        0 | ViT-B-32-quickgelu/openai | 
(3 rows)

```
## Output: library totals
```
 photos | exact_copies | screenshots | dup_groups | auto_collections 
--------+--------------+-------------+------------+------------------
    951 |           10 |          14 |         74 |               60
(1 row)

```
