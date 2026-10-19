# embed-service: sample input -> output

```
POST /embed/text {"texts": ["a dog on a beach"]}
{
 "model": "ViT-B-32-quickgelu/openai",
 "dim": 512,
 "embeddings": [
  [
   0.009,
   0.03,
   -0.0522,
   -0.0009,
   0.0041,
   -0.0101,
   -0.0273,
   -0.0618,
   "\u2026"
  ]
 ],
 "took_ms": 1679.6
}
```
```
POST /embed/image {"paths": ["raw/library/2023/02/IMG_0001.jpg"]}
{
 "model": "ViT-B-32-quickgelu/openai",
 "device": "cuda",
 "took_ms": 12262.3,
 "items": [
  {
   "name": "raw/library/2023/02/IMG_0001.jpg",
   "aesthetic": 4.841229438781738,
   "embedding": [
    0.0002,
    0.0022,
    0.0199,
    0.0224,
    0.0247,
    0.0055,
    -0.0125,
    0.0463,
    "\u2026"
   ]
  }
 ]
}
```
