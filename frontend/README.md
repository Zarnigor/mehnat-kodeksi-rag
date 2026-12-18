# Frontend

Next.js (App Router, TypeScript, Tailwind) chat UI for the Mehnat kodeksi RAG API.

```bash
npm install
npm run dev        # http://localhost:3000, API at NEXT_PUBLIC_API_URL (default http://localhost:8000)
npm run lint
npm run build
```

All API calls live in `lib/api.ts`. Chat history is kept in React state only.
