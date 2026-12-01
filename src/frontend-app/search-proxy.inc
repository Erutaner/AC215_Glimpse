# Shared settings for the /api/demo/* routes to the search service (see default.conf).
proxy_http_version 1.1;
proxy_set_header Host $host;
proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
proxy_set_header X-Request-ID $glimpse_request_id;
# The service echoes the id; replace it with nginx's so the header appears once.
proxy_hide_header X-Request-ID;
add_header X-Request-ID $glimpse_request_id always;
proxy_read_timeout 60s;
# Only when the service cannot be reached; its own 4xx/5xx bodies pass through.
error_page 502 504 = @search_unavailable;
