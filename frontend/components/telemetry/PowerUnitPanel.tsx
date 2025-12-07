"use client";

import React from 'react';
import { motion } from 'framer-motion';

/**
 * PowerUnitPanel - ERS, Fuel, and Engine Mode monitoring
 * 
 * Features:
 * - ERS deployment/harvest bar
 * - Fuel remaining percentage
 * - Engine mode indicator (DEPLOY/BALANCED/HARVEST)
 * - Animated transitions
 */

interface PowerUnitPanelProps {
    /** ERS battery percentage (0-100) */
    ersPercent: number;
    /** Fuel remaining percentage (0-100) */
    fuelPercent?: number;
    /** Engine mode: 'deploy' | 'balanced' | 'harvest' */
    engineMode?: 'deploy' | 'balanced' | 'harvest';
    /** Compact mode for smaller spaces */
    compact?: boolean;
}

const ENGINE_MODES = {
    deploy: { label: 'DEPLOY', color: '#ef4444', icon: '⚡' },
    balanced: { label: 'BALANCED', color: '#facc15', icon: '◎' },
    harvest: { label: 'HARVEST', color: '#22c55e', icon: '⟳' },
};

export const PowerUnitPanel: React.FC<PowerUnitPanelProps> = React.memo(({
    ersPercent,
    fuelPercent = 50,
    engineMode = 'balanced',
    compact = false,
}) => {
    const mode = ENGINE_MODES[engineMode];

    // ERS color based on level
    const ersColor = ersPercent > 60 ? '#22c55e' : ersPercent > 30 ? '#facc15' : '#ef4444';

    // Fuel color based on level
    const fuelColor = fuelPercent > 40 ? '#00f0ff' : fuelPercent > 20 ? '#facc15' : '#ef4444';

    if (compact) {
        return (
            <div className="flex items-center gap-3">
                {/* ERS Mini */}
                <div className="flex items-center gap-1">
                    <span className="text-[9px] text-gray-500">ERS</span>
                    <div className="w-12 h-2 bg-black/40 rounded-full overflow-hidden">
                        <motion.div
                            className="h-full rounded-full"
                            style={{ backgroundColor: ersColor }}
                            animate={{ width: `${ersPercent}%` }}
                            transition={{ duration: 0.3 }}
                        />
                    </div>
                    <span className="text-xs font-mono" style={{ color: ersColor }}>
                        {Math.round(ersPercent)}%
                    </span>
                </div>

                {/* Fuel Mini */}
                <div className="flex items-center gap-1">
                    <span className="text-[9px] text-gray-500">FUEL</span>
                    <div className="w-10 h-2 bg-black/40 rounded-full overflow-hidden">
                        <motion.div
                            className="h-full rounded-full"
                            style={{ backgroundColor: fuelColor }}
                            animate={{ width: `${fuelPercent}%` }}
                            transition={{ duration: 0.3 }}
                        />
                    </div>
                    <span className="text-xs font-mono" style={{ color: fuelColor }}>
                        {Math.round(fuelPercent)}%
                    </span>
                </div>
            </div>
        );
    }

    return (
        <div className="flex flex-col gap-3 p-3 bg-black/40 rounded-xl border border-white/5">
            {/* Header */}
            <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold tracking-[0.2em] text-gray-500">POWER UNIT</span>
                <motion.div
                    className="px-2 py-0.5 rounded text-[10px] font-bold"
                    style={{
                        backgroundColor: `${mode.color}20`,
                        color: mode.color,
                        border: `1px solid ${mode.color}40`
                    }}
                    animate={{ opacity: [0.7, 1, 0.7] }}
                    transition={{ duration: 2, repeat: Infinity }}
                >
                    {mode.icon} {mode.label}
                </motion.div>
            </div>

            {/* ERS Bar */}
            <div className="space-y-1">
                <div className="flex justify-between items-center">
                    <span className="text-[9px] text-gray-500">⚡ ERS BATTERY</span>
                    <span className="text-sm font-mono font-bold" style={{ color: ersColor }}>
                        {Math.round(ersPercent)}%
                    </span>
                </div>
                <div className="h-3 bg-black/50 rounded-full overflow-hidden relative">
                    {/* Segments */}
                    <div className="absolute inset-0 flex">
                        {[...Array(20)].map((_, i) => (
                            <div key={i} className="flex-1 border-r border-black/30 last:border-0" />
                        ))}
                    </div>
                    <motion.div
                        className="h-full rounded-full relative z-10"
                        style={{
                            background: `linear-gradient(90deg, ${ersColor}80, ${ersColor})`,
                            boxShadow: `0 0 10px ${ersColor}60`
                        }}
                        animate={{ width: `${ersPercent}%` }}
                        transition={{ duration: 0.5, ease: "easeOut" }}
                    />
                </div>
            </div>

            {/* Fuel Bar */}
            <div className="space-y-1">
                <div className="flex justify-between items-center">
                    <span className="text-[9px] text-gray-500">⛽ FUEL LOAD</span>
                    <span className="text-sm font-mono font-bold" style={{ color: fuelColor }}>
                        {Math.round(fuelPercent)}%
                    </span>
                </div>
                <div className="h-2 bg-black/50 rounded-full overflow-hidden">
                    <motion.div
                        className="h-full rounded-full"
                        style={{
                            background: `linear-gradient(90deg, ${fuelColor}60, ${fuelColor})`,
                            boxShadow: `0 0 8px ${fuelColor}40`
                        }}
                        animate={{ width: `${fuelPercent}%` }}
                        transition={{ duration: 0.5, ease: "easeOut" }}
                    />
                </div>
            </div>
        </div>
    );
});

PowerUnitPanel.displayName = 'PowerUnitPanel';

export default PowerUnitPanel;
