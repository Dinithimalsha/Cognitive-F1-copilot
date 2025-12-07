"use client";

import { motion } from 'framer-motion';
import { useEffect, useState } from 'react';

interface HolographicTireProps {
    position: 'FL' | 'FR' | 'RL' | 'RR';
    temperature: number;
}

export default function HolographicTire({ position, temperature }: HolographicTireProps) {
    const [rotation, setRotation] = useState(0);

    // Simulate tire rotation
    useEffect(() => {
        const interval = setInterval(() => {
            setRotation(prev => (prev + 2) % 360);
        }, 50);
        return () => clearInterval(interval);
    }, []);

    // Temperature color mapping
    const getTempColor = (temp: number) => {
        if (temp < 70) return 'from-blue-500 to-cyan-400';  // Cold
        if (temp < 85) return 'from-cyan-400 to-quantum-mint';  // Optimal
        if (temp < 100) return 'from-quantum-mint to-solar-amber';  // Warm
        if (temp < 110) return 'from-solar-amber to-tungsten-orange';  // Hot
        return 'from-tungsten-orange to-hyper-red';  // Critical
    };

    const tempColor = getTempColor(temperature);
    const tempStatus = temperature < 70 ? 'COLD' : temperature > 105 ? 'HOT' : 'OPTIMAL';

    return (
        <motion.div
            initial={{ scale: 0, rotate: -180 }}
            animate={{ scale: 1, rotate: 0 }}
            transition={{ type: 'spring', stiffness: 200, damping: 15 }}
            className="glass-panel p-4 chamfer-sm flex flex-col items-center justify-center relative"
        >
            {/* Position Label */}
            <div className="text-titanium-grey text-xs absolute top-2 left-2">
                {position}
            </div>

            {/* Holographic Tire (2D representation, will be 3D with Three.js) */}
            <div className="relative w-20 h-20">
                <motion.div
                    className={`w-full h-full rounded-full bg-gradient-to-br ${tempColor} opacity-80`}
                    animate={{ rotate: rotation }}
                    transition={{ duration: 0.05, ease: 'linear' }}
                    style={{
                        boxShadow: `0 0 20px rgba(0, 255, 157, 0.5), inset 0 0 20px rgba(0, 0, 0, 0.5)`,
                    }}
                >
                    {/* Inner ring */}
                    <div className="absolute inset-3 rounded-full bg-chassis/80 border border-white/20" />
                </motion.div>
            </div>

            {/* Temperature Display */}
            <div className="mt-3 text-center">
                <div className={`text-xl font-rajdhani font-bold data-mono ${temperature > 105 ? 'text-hyper-red text-glow-amber' :
                        temperature < 70 ? 'text-synapse-cyan text-glow-cyan' :
                            'text-quantum-mint text-glow-mint'
                    }`}>
                    {Math.round(temperature)}°C
                </div>
                <div className="text-titanium-grey text-[10px] mt-1">
                    {tempStatus}
                </div>
            </div>
        </motion.div>
    );
}
