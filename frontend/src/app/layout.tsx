import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Forensic Vision AI — Offline Digital Forensic Visual Triage",
  description:
    "Strictly read-only offline digital forensic visual triage workstation powered by ONNX Runtime and SQLite WAL chain-of-custody.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#090b0f] text-zinc-100 antialiased selection:bg-sky-500/30 selection:text-sky-100">
        {children}
      </body>
    </html>
  );
}
