FROM node:22-alpine AS build

WORKDIR /app

ARG PUBLIC_API_BASE=http://localhost:8001
ENV PUBLIC_API_BASE=$PUBLIC_API_BASE

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80
