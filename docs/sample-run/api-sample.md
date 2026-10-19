# api-service: sample requests -> responses

## POST /api/v1/search {"query":"a dog on a beach","k":3}
```json
{
 "query": "a dog on a beach",
 "plan": {
  "intent": "search",
  "prompts": [
   "a dog on a beach"
  ],
  "concept": null,
  "filters": {
   "year": null,
   "month": null,
   "country": null,
   "city": null,
   "place": null,
   "camera": null,
   "date_from": null,
   "date_to": null,
   "collection_id": null,
   "event_id": null,
   "favorites_only": false,
   "include_screenshots": false,
   "screenshots_only": false,
   "tag": null
  },
  "group_by": null,
  "rationale": null,
  "used_llm": false
 },
 "results": [
  {
   "photo": {
    "id": "ace9b60e8a42",
    "taken_at": "2024-09-07T23:02:43Z",
    "place": "San Francisco, California",
    "camera": "Apple iPhone 13 Pro",
    "tags": [
     "dog",
     "fox",
     "puppy"
    ],
    "thumb_url": "/media/thumbs/ace9b60e8a42.jpg"
   },
   "score": 0.2891,
   "matched_tags": [
    "dog",
    "fox",
    "puppy"
   ]
  },
  {
   "photo": {
    "id": "81b79c3c2a2f",
    "taken_at": "2025-10-22T17:25:55Z",
    "place": "Colares, Portugal",
    "camera": "Canon EOS 1300D",
    "tags": [
     "beach",
     "cliff",
     "person surfing",
     "person running",
     "person swimming"
    ],
    "thumb_url": "/media/thumbs/81b79c3c2a2f.jpg"
   },
   "score": 0.2812,
   "matched_tags": [
    "beach",
    "person surfing",
    "person running",
    "person swimming"
   ]
  },
  {
   "photo": {
    "id": "6b80fe3dcbbd",
    "taken_at": "2025-10-22T17:25:57Z",
    "place": "Colares, Portugal",
    "camera": "Canon EOS 1300D",
    "tags": [
     "beach",
     "person running",
     "cliff",
     "person surfing",
     "sandcastle"
    ],
    "thumb_url": "/media/thumbs/6b80fe3dcbbd.jpg"
   },
   "score": 0.2727,
   "matched_tags": [
    "beach",
    "person running",
    "person surfing",
    "sandcastle"
   ]
  }
 ],
 "total_candidates": 50,
 "took_ms": 1205.0,
 "model": "ViT-B-32-quickgelu/openai"
}
```

## POST /api/v1/search {"query":"snowy mountains in Iceland last summer","k":3}
```json
{
 "query": "snowy mountains in Iceland last summer",
 "plan": {
  "intent": "search",
  "prompts": [
   "snowy mountains",
   "snow-capped mountains"
  ],
  "concept": null,
  "filters": {
   "year": null,
   "month": null,
   "country": "Iceland",
   "city": null,
   "place": null,
   "camera": null,
   "date_from": null,
   "date_to": null,
   "collection_id": null,
   "event_id": null,
   "favorites_only": false,
   "include_screenshots": false,
   "screenshots_only": false,
   "tag": null
  },
  "group_by": null,
  "rationale": "No photos matched the time filter; showing results without that filter.",
  "used_llm": true
 },
 "results": [
  {
   "photo": {
    "id": "33bb4e20cbee",
    "taken_at": "2025-07-21T20:04:20Z",
    "place": "Saudarkrokur, Iceland",
    "camera": "Sony ILCE-7R",
    "tags": [
     "snowy mountains",
     "mountain",
     "fog",
     "national park",
     "clouds"
    ],
    "thumb_url": "/media/thumbs/33bb4e20cbee.jpg"
   },
   "score": 0.28,
   "matched_tags": [
    "snowy mountains",
    "mountain",
    "national park",
    "clouds"
   ]
  },
  {
   "photo": {
    "id": "af951dce3467",
    "taken_at": "2025-07-18T20:14:37Z",
    "place": "Saudarkrokur, Iceland",
    "camera": "Apple iPhone 16 Pro",
    "tags": [
     "snowy mountains",
     "mountain",
     "glacier",
     "cliff",
     "ski resort"
    ],
    "thumb_url": "/media/thumbs/af951dce3467.jpg"
   },
   "score": 0.2634,
   "matched_tags": [
    "snowy mountains",
    "mountain",
    "glacier",
    "ski resort"
   ]
  },
  {
   "photo": {
    "id": "9e049a0f99b6",
    "taken_at": "2025-07-18T20:14:29Z",
    "place": "Saudarkrokur, Iceland",
    "camera": "Apple iPhone 16 Pro",
    "tags": [
     "mountain",
     "snowy mountains",
     "glacier",
     "cliff"
    ],
    "thumb_url": "/media/thumbs/9e049a0f99b6.jpg"
   },
   "score": 0.2626,
   "matched_tags": [
    "mountain",
    "snowy mountains",
    "glacier"
   ]
  }
 ],
 "total_candidates": 26,
 "took_ms": 1999.7,
 "model": "ViT-B-32-quickgelu/openai"
}
```

## POST /api/v1/query {"question":"How many photos of dogs did I take in 2025?"}
```json
{
 "question": "How many photos of dogs did I take in 2025?",
 "plan": {
  "intent": "count",
  "prompts": [
   "a dog"
  ],
  "concept": "a dog",
  "filters": {
   "year": null,
   "month": null,
   "country": null,
   "city": null,
   "place": null,
   "camera": null,
   "date_from": "2025-01-01",
   "date_to": "2026-01-01",
   "collection_id": null,
   "event_id": null,
   "favorites_only": false,
   "include_screenshots": false,
   "screenshots_only": false,
   "tag": null
  },
  "group_by": null,
  "rationale": "The user is asking to count photos of dogs in a specific year. The intent is 'count', the concept is 'a dog', and the date filter is set for the year 2025.",
  "used_llm": true
 },
 "answer": "About 20 photos of a dog between 2025-01-01 and 2026-01-01: 7 confident matches and 13 that might be.",
 "count": 20,
 "confident": 7,
 "uncertain": 13,
 "stats": null,
 "photos": [
  {
   "id": "f24769c9f348",
   "place": "San Francisco, California"
  },
  {
   "id": "b30f7b4a091f",
   "place": "San Francisco, California"
  },
  {
   "id": "92c5fa9901a6",
   "place": "Albufeira, Portugal"
  },
  {
   "id": "1fec50ed1dc2",
   "place": "Los Angeles, California"
  },
  {
   "id": "5b2392071758",
   "place": "San Francisco, California"
  }
 ],
 "took_ms": 4324.0
}
```

## POST /api/v1/chat {"message":"What did I do on my Japan trip? Show me a couple of highlights."}
```json
{
 "session_id": "6b47bae527ea",
 "answer": "You traveled across Japan in March 2026, exploring bustling cities, historic shrines, coastal areas, and quiet spots with wildlife and nature. Here are a few highlights from the trip: * Wandering through Tokyo's illuminated, rain-slicked streets lined with taxis and glowing neon signs.\n* Visiting shrines in Kyoto, watching someone in traditional kimono at a shrine surrounded by sake barrels and hanging lanterns.\n* Meeting the friendly wild deer in Nara.\n* Watching a glowing jellyfish drift at the aquarium in Osaka.\n* Enjoying panoramic city views over Matsuyama framed by dark forest hills at twilight.\n* Taking in sweeping views high above the urban landscape in Urayasu.",
 "photos": [
  {
   "id": "1c4cbf9231d1",
   "place": "Tokyo, Japan",
   "taken_at": "2026-03-07T09:27:24Z"
  },
  {
   "id": "b56f651724cd",
   "place": "Kyoto, Japan",
   "taken_at": "2026-03-10T08:29:40Z"
  },
  {
   "id": "e5b091c994c1",
   "place": "Nara-shi, Japan",
   "taken_at": "2026-03-08T03:18:53Z"
  },
  {
   "id": "11103df48341",
   "place": "Osaka-shi, Japan",
   "taken_at": "2026-03-07T02:38:04Z"
  },
  {
   "id": "e5c00dd0e5ca",
   "place": "Matsuyama, Japan",
   "taken_at": "2026-03-10T10:46:16Z"
  },
  {
   "id": "e87bb209f446",
   "place": "Urayasu, Japan",
   "taken_at": "2026-03-09T04:01:06Z"
  }
 ],
 "tool_calls": [
  {
   "name": "list_collections",
   "args": {},
   "result_summary": "61 collections"
  },
  {
   "name": "list_photos",
   "args": {
    "k": 15,
    "country": "Japan",
    "sort": "oldest"
   },
   "result_summary": "15 of 35 photos"
  },
  {
   "name": "list_photos",
   "args": {
    "country": "Japan",
    "sort": "oldest",
    "date_from": "2026-03-09",
    "k": 20
   },
   "result_summary": "20 of 21 photos"
  },
  {
   "name": "search_photos",
   "args": {
    "country": "Japan",
    "query": "temple deer mount fuji street"
   },
   "result_summary": "8 results for \u00e2\u20ac\u0153temple deer mount fuji street\u00e2\u20ac\udc9d"
  }
 ],
 "model": "gemini/gemini-3.8-flash",
 "took_ms": 18132.3
}
```

## GET /api/v1/stats?by=country
```json
{
    "by": "country",
    "rows": [
        {
            "key": "United States",
            "label": "United States",
            "count": 430
        },
        {
            "key": "",
            "label": "Unknown",
            "count": 60
        },
        {
            "key": "Canada",
            "label": "Canada",
            "count": 51
        },
        {
            "key": "Portugal",
            "label": "Portugal",
            "count": 49
        },
        {
            "key": "Italy",
            "label": "Italy",
            "count": 38
        },
        {
            "key": "Australia",
            "label": "Australia",
            "count": 37
        }
    ],
    "total": 937
}
```
