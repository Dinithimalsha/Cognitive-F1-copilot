import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
    title: "Project JANUS | Neural Track Interface",
    description: "Cognitive F1 2026 Race Co-Pilot - 2030 Edition",
};

export default function RootLayout({
    children,
}: Readonly<{
    children: React.Node;
}>) {
    return (
        <html lang="en" className="dark">
            <head>
                <link rel="preconnect" href="https://fonts.googleapis.com" />
                <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
            </head>
            <body className="min-h-screen overflow-hidden">
                {children}
            </body>
        </html>
    );
}
