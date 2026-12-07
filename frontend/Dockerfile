FROM node:20-alpine
WORKDIR /app
COPY frontend/package.json ./package.json
RUN npm install --no-audit --no-fund
COPY frontend ./
EXPOSE 5173
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
