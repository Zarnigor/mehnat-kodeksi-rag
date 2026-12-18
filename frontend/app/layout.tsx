import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Mehnat kodeksi · savol-javob",
  description: "O'zbekiston Respublikasi Mehnat kodeksi bo'yicha savol-javob (Qdrant va Milvus taqqoslash)",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="uz" className="h-full antialiased">
      <body className="h-full">{children}</body>
    </html>
  );
}
