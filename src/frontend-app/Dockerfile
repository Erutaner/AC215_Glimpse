# Static web app served by nginx. nginx also proxies /api to the API service and
# serves thumbnails/display images straight from the shared data volume.
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY search-proxy.inc /etc/nginx/conf.d/search-proxy.inc
COPY public/ /usr/share/nginx/html/
EXPOSE 80
