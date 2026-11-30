import type { Metadata } from "next";
import { Geist } from "next/font/google";
import "./globals.css";

// Police hébergée par Next.js au build : aucun appel à Google depuis le navigateur.
const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });

// Titre de l'onglet du navigateur et description pour les moteurs de recherche.
export const metadata: Metadata = {
  title: "RegAssist",
  description: "Assistant cité sur l'AI Act, le RGPD et DORA",
};

// Squelette HTML commun à toutes les pages ; `children` = la page affichée.
export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    // lang="fr" : bonne prononciation par les lecteurs d'écran
    <html lang="fr" className={`${geistSans.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">{children}</body>
    </html>
  );
}
