import type { Config } from "tailwindcss";

const config: Config = {
    content: [
        "./pages/**/*.{js,ts,jsx,tsx,mdx}",
        "./components/**/*.{js,ts,jsx,tsx,mdx}",
        "./app/**/*.{js,ts,jsx,tsx,mdx}",
    ],
    theme: {
        extend: {
            colors: {
                // The Dark Photon Palette (2030 Edition)
                void: '#030304',          // Purest manageable black
                chassis: '#0B0C10',       // Matte carbon finish

                // Semantic Signal Palette (Neon-Pastel Hybrid)
                'synapse-cyan': '#00F0FF',     // AI voice / Strategy
                'quantum-mint': '#00FF9D',     // Optimal / Positive
                'solar-amber': '#FFD600',      // Caution / Warning
                'hyper-red': '#FF2A6D',        // Critical / Failure
                'titanium-grey': '#566275',    // Ghost layer / Secondary

                // Additional gradients
                'plasma-white': '#F8FAFC',
                'thermal-green': '#10B981',
                'tungsten-orange': '#FF6D00',
                'crimson-laser': '#FF003C',
                'ultraviolet': '#7000FF',
            },
            fontFamily: {
                rajdhani: ['Rajdhani', 'sans-serif'],
                spaceGrotesk: ['Space Grotesk', 'monospace'],
            },
            backgroundImage: {
                'carbon-texture': "url('data:image/svg+xml,%3Csvg viewBox=\"0 0 200 200\" xmlns=\"http://www.w3.org/2000/svg\"%3E%3Cfilter id=\"noiseFilter\"%3E%3CfeTurbulence type=\"fractalNoise\" baseFrequency=\"0.9\" numOctaves=\"4\" /%3E%3C/filter%3E%3Crect width=\"100%25\" height=\"100%25\" filter=\"url(%23noiseFilter)\" opacity=\"0.05\"/%3E%3C/svg%3E')",
            },
            backdropBlur: {
                '2xl': '24px',
            },
            boxShadow: {
                'glass': 'inset 0 0 20px rgba(0, 0, 0, 0.5), 0 0 0 1px rgba(0, 0, 0, 1)',
                'neon-cyan': '0 0 10px rgba(0, 240, 255, 0.5), 0 0 20px rgba(0, 240, 255, 0.3)',
                'neon-mint': '0 0 10px rgba(0, 255, 157, 0.5), 0 0 20px rgba(0, 255, 157, 0.3)',
                'neon-amber': '0 0 10px rgba(255, 214, 0, 0.5), 0 0 20px rgba(255, 214, 0, 0.3)',
            },
            animation: {
                'pulse-slow': 'pulse 1s cubic-bezier(0.4, 0, 0.6, 1) infinite',
                'pulse-fast': 'pulse 0.5s cubic-bezier(0.4, 0, 0.6, 1) infinite',
                'slide-in': 'slideIn 0.5s cubic-bezier(0.25, 1, 0.5, 1)',
            },
            keyframes: {
                slideIn: {
                    '0%': { transform: 'translateX(100px)', opacity: '0', filter: 'blur(4px)' },
                    '100%': { transform: 'translateX(0)', opacity: '1', filter: 'blur(0)' },
                },
            },
        },
    },
    plugins: [],
};

export default config;
