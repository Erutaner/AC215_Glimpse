# data-collector: sample input -> output

## Input: Unsplash Lite rows (photos.tsv000, first 3 usable columns)
```
photo_id	photo_url	photo_image_url	photo_submitted_at	photo_featured	photo_width	photo_height	photo_aspect_ratio	photo_description	photographer_username	photographer_first_name	photographer_last_name	exif_camera_make	exif_camera_model	exif_iso	exif_aperture_value	exif_focal_length	exif_exposure_time
luPOnViYl7I	https://unsplash.com/photos/luPOnViYl7I	https://images.unsplash.com/photo-1416138782774-a2149bc6d102	2014-11-16 11:48:22.003158	t	3110	2074	1.5		tanguysauvin	Tanguy	Sauvin												1894069	11058	black water strider					LLIFY%Rp0Kxuof?bV@IU01-:%LM{
OdAqbedkfiA	https://unsplash.com/photos/OdAqbedkfiA	https://images.unsplash.com/28/tree-sky.jpg	2014-02-17 12:45:34	t	1500	2250	0.67000000000000004	Conifers at the foot of snowy mountains	sylwiabartyzel	Sylwia	Bartyzel												8288693	40344	silhouette of trees and snowy mountains					L-JI30ofRjRj
w9UQ02x-QsU	https://unsplash.com/photos/

```
## Output: library files
```
.collector-done.json
2023/02/IMG_0001.jpg
2023/02/IMG_0002.jpg
2023/02/IMG_0003.jpg
2023/02/IMG_0004.jpg
2023/02/IMG_0005.jpg
2023/02/IMG_0006.jpg
2023/02/IMG_0007.jpg
2023/02/IMG_0008.jpg
2023/02/IMG_0009.jpg
2023/02/IMG_0010.jpg
2023/02/IMG_0011.jpg
... 962 files total
```
## Output: EXIF written into one file
```
/data/raw/library/2023/02/IMG_0001.jpg
0th  Make                 b'Hasselblad'
0th  Model                b'L1D-20c'
0th  DateTime             b'2023:02:05 10:43:37'
0th  Artist               b'Denys Nevozhai (Unsplash)'
Exif ExposureTime         (1, 200)
Exif FNumber              (5, 1)
Exif ISOSpeedRatings      100
Exif DateTimeOriginal     b'2023:02:05 10:43:37'
Exif OffsetTimeOriginal   b'-08:00'
Exif FocalLength          (103, 10)
GPS  GPSLatitudeRef       b'N'
GPS  GPSLatitude          ((37, 1), (46, 1), (577694, 10000))
GPS  GPSLongitudeRef      b'W'
GPS  GPSLongitude         ((122, 1), (25, 1), (531508, 10000))
```
## Summary
```json
{
  "fingerprint": "6ccaf2ea169c8195",
  "seed": 215,
  "n_files": 961,
  "n_originals": 820,
  "n_variants": 117,
  "n_copies": 10,
  "n_screenshots": 14,
  "n_trips": 23,
  "n_download_failed": 0,
  "uploaded_to_gcs": 961,
  "gcs_bucket": "glimpse-512102-data",
  "source_dataset": "Unsplash Lite research dataset (https://unsplash.com/data), photos.tsv000 size 9117017 bytes",
  "took_seconds": 273.6
}```
