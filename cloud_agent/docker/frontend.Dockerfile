FROM node:22-alpine AS build
WORKDIR /src
COPY front/cloud_agent/package*.json ./
RUN npm install --legacy-peer-deps
COPY front/cloud_agent/ ./
RUN npm run build-only

FROM nginx:1.27-alpine
COPY --from=build /src/dist /usr/share/nginx/html
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
