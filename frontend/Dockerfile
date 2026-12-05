# Image du front Next.js, en deux étapes : on construit, puis on ne garde que le nécessaire.
# Construire depuis frontend/ :
#   docker build --build-arg NEXT_PUBLIC_API_URL=https://… -t regassist-front frontend

# --- Étape 1 : build -------------------------------------------------------------------
FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci  # versions exactes de package-lock.json
COPY . .
# L'adresse de l'API est figée dans le JavaScript au moment du build.
ARG NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL \
    NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# --- Étape 2 : exécution (sans node_modules complet ni code source) ---------------------
FROM node:20-alpine
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=8080 \
    HOSTNAME=0.0.0.0
# « standalone » : un server.js et les seules dépendances utilisées.
COPY --from=build /app/.next/standalone ./
COPY --from=build /app/.next/static ./.next/static
# Utilisateur sans privilèges fourni par l'image node.
USER node
EXPOSE 8080
CMD ["node", "server.js"]
