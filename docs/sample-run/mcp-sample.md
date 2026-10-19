# mcp-service: tools/list and one tool call

```json
[
 {
  "name": "library_overview",
  "description": "Overview of the photo library: counts, date range, top places, cameras, collections. Call "
 },
 {
  "name": "search_photos",
  "description": "Find photos by describing what they show (CLIP visual search), optionally restricted by da"
 },
 {
  "name": "count_photos",
  "description": "Count photos. With `concept` (e.g. 'a dog') counts photos showing it via CLIP and reports "
 },
 {
  "name": "photo_stats",
  "description": "Counts per group. `by` is one of: year, month, month_of_year, country, city, camera, weekd"
 },
 {
  "name": "get_photo",
  "description": "Full details of one photo: date, place, camera settings, detected concepts, duplicate grou"
 },
 {
  "name": "list_collections",
  "description": "Collections: automatic trips/events and the user's own albums, with counts and date ranges"
 },
 {
  "name": "list_photos",
  "description": "List photos by metadata only (no visual content), e.g. everything from a trip or a month."
 }
]
```
```json
{
 "jsonrpc": "2.0",
 "id": 2,
 "result": {
  "content": [
   {
    "text": "{\"count\": 35, \"method\": \"metadata\"}",
    "type": "text"
   }
  ],
  "isError": false,
  "structuredContent": {
   "result": "{\"count\": 35, \"method\": \"metadata\"}"
  }
 }
}
```
