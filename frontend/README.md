# CommerceOps-AI Frontend

The frontend uses Next.js and communicates with the FastAPI backend through server-side route handlers.

## Requirements

- Node.js and npm
- The CommerceOps-AI backend running locally

## Environment configuration

From the `frontend` directory:

    cp .env.local.example .env.local

Configure `.env.local`:

- `NEXT_PUBLIC_USE_MOCK=0` disables mock responses.
- `BACKEND_URL=http://localhost:8000` points to the local backend.
- `API_KEY` must match the backend's `API_KEY` configuration.

Keep `.env.local` private. Do not commit secrets.

## Install and run

From the `frontend` directory:

    npm install
    npm run dev

Open http://localhost:3000 in your browser.

The backend must be running for live API responses.

## Production build

    npm run build
    npm run start
