"use client";

import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

interface StrategyDeckProps {
    telemetry: any;
}

// Premium Design System
const DESIGN = {
    colors: {
        primary: '#00f0ff',      // Cyber cyan
        secondary: '#8b5cf6',    // Violet
        accent: '#f0abfc',       // Pink glow
        success: '#22c55e',      // Bright green
        warning: '#facc15',      // Yellow
        danger: '#ef4444',       // Red
        surface: 'rgba(15, 15, 20, 0.85)',
        glass: 'rgba(255, 255, 255, 0.03)',
    },
    blur: 'blur(20px)',
    borderRadius: '1rem',
};

// Animated Data Display Component
const DataValue: React.FC<{ value: string | number; label: string; color?: string; size?: 'sm' | 'md' | 'lg' }> =
    ({ value, label, color = '#fff', size = 'md' }) => {
        const sizeClasses = {
            sm: 'text-lg',
            md: 'text-2xl',
            lg: 'text-4xl',
        };

        return (
            <div className="flex flex-col items-center">
                <motion.span
                    className={`${sizeClasses[size]} font-black tabular-nums tracking-tight`}
                    style={{ color, textShadow: `0 0 20px ${color}50` }}
                    initial={{ opacity: 0, scale: 0.5 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ type: "spring", damping: 12 }}
                >
                    {value}
                </motion.span>
                <span className="text-[10px] font-medium tracking-[0.2em] text-gray-500 uppercase mt-1">{label}</span>
            </div>
        );
    };

// Circular Progress Ring
const ProgressRing: React.FC<{ progress: number; color: string; size?: number; strokeWidth?: number; children?: React.ReactNode }> =
    ({ progress, color, size = 80, strokeWidth = 6, children }) => {
        const radius = (size - strokeWidth) / 2;
        const circumference = radius * 2 * Math.PI;
        const offset = circumference - (progress / 100) * circumference;

        return (
            <div className="relative" style={{ width: size, height: size }}>
                <svg className="w-full h-full -rotate-90">
                    <defs>
                        <linearGradient id={`gradient-${color}`} x1="0%" y1="0%" x2="100%" y2="0%">
                            <stop offset="0%" stopColor={color} stopOpacity="0.3" />
                            <stop offset="100%" stopColor={color} />
                        </linearGradient>
                    </defs>
                    {/* Background Ring */}
                    <circle
                        cx={size / 2} cy={size / 2} r={radius}
                        fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth={strokeWidth}
                    />
                    {/* Progress Ring */}
                    <motion.circle
                        cx={size / 2} cy={size / 2} r={radius}
                        fill="none"
                        stroke={`url(#gradient-${color})`}
                        strokeWidth={strokeWidth}
                        strokeLinecap="round"
                        strokeDasharray={circumference}
                        initial={{ strokeDashoffset: circumference }}
                        animate={{ strokeDashoffset: offset }}
                        transition={{ duration: 1, ease: "easeOut" }}
                        style={{ filter: `drop-shadow(0 0 8px ${color})` }}
                    />
                </svg>
                <div className="absolute inset-0 flex items-center justify-center">
                    {children}
                </div>
            </div>
        );
    };

// Status Indicator Dot
const StatusDot: React.FC<{ active?: boolean; color?: string }> = ({ active = true, color = DESIGN.colors.primary }) => (
    <motion.div
        className="w-2 h-2 rounded-full"
        style={{ backgroundColor: color, boxShadow: `0 0 10px ${color}` }}
        animate={active ? { opacity: [0.5, 1, 0.5], scale: [0.9, 1.1, 0.9] } : {}}
        transition={{ duration: 2, repeat: Infinity }}
    />
);

// Glass Panel Container
const GlassPanel: React.FC<{ children: React.ReactNode; className?: string; glow?: string }> =
    ({ children, className = '', glow }) => (
        <div
            className={`relative rounded-2xl overflow-hidden ${className}`}
            style={{
                background: DESIGN.colors.surface,
                backdropFilter: DESIGN.blur,
                boxShadow: glow ? `inset 0 0 30px ${glow}15, 0 0 40px ${glow}10` : 'none',
                border: `1px solid rgba(255,255,255,0.08)`,
            }}
        >
            {/* Top Highlight */}
            <div className="absolute top-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-white/20 to-transparent" />
            {children}
        </div>
    );

const StrategyDeck: React.FC<StrategyDeckProps> = ({ telemetry }) => {
    if (!telemetry) return null;

    const tireModel = telemetry.ai_perception?.tire_model;
    const strategyData = telemetry.ai_perception?.strategy || [];
    const weather = telemetry.weather || { condition: 'dry', rain_intensity: 0, track_wetness: 0 };

    const tireHealth = tireModel ? Math.max(0, 100 - (tireModel.wear * 100)) : 100;
    const bestStrategy = strategyData.length > 0 ? strategyData[0] : null;

    // Dynamic colors based on data
    const tireColor = tireHealth > 60 ? DESIGN.colors.success : tireHealth > 30 ? DESIGN.colors.warning : DESIGN.colors.danger;
    const weatherColor = {
        dry: DESIGN.colors.warning,
        damp: DESIGN.colors.primary,
        wet: '#3b82f6',
        monsoon: DESIGN.colors.danger,
    }[weather.condition] || DESIGN.colors.primary;

    const compoundStyles: Record<string, { bg: string; text: string; glow: string }> = {
        SOFT: { bg: 'linear-gradient(135deg, #dc2626, #f87171)', text: '#fff', glow: '#dc2626' },
        MEDIUM: { bg: 'linear-gradient(135deg, #d97706, #fbbf24)', text: '#000', glow: '#d97706' },
        HARD: { bg: 'linear-gradient(135deg, #e5e5e5, #ffffff)', text: '#000', glow: '#999' },
        INTERMEDIATE: { bg: 'linear-gradient(135deg, #059669, #34d399)', text: '#000', glow: '#059669' },
        WET: { bg: 'linear-gradient(135deg, #2563eb, #60a5fa)', text: '#fff', glow: '#2563eb' },
    };

    const currentCompound = tireModel?.compound || 'SOFT';
    const compoundStyle = compoundStyles[currentCompound] || compoundStyles.SOFT;

    // Weather icon based on condition
    const WeatherIcon = () => {
        const icons = {
            dry: (
                <motion.div
                    className="relative"
                    animate={{ rotate: 360 }}
                    transition={{ duration: 20, repeat: Infinity, ease: "linear" }}
                >
                    <div className="w-12 h-12 rounded-full bg-gradient-to-br from-yellow-300 to-orange-500"
                        style={{ boxShadow: `0 0 30px ${weatherColor}` }} />
                </motion.div>
            ),
            damp: (
                <div className="relative">
                    <svg width="48" height="48" viewBox="0 0 48 48">
                        <path d="M38 36c1.1 0 2-.9 2-2v-2c0-3.3-2.7-6-6-6h-2v-4c0-5.5-4.5-10-10-10s-10 4.5-10 10v4h-2c-3.3 0-6 2.7-6 6v2c0 1.1.9 2 2 2"
                            fill="url(#cloudGrad)" stroke={weatherColor} strokeWidth="1" />
                        <defs>
                            <linearGradient id="cloudGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                                <stop offset="0%" stopColor="#64748b" />
                                <stop offset="100%" stopColor="#334155" />
                            </linearGradient>
                        </defs>
                        <motion.circle cx="16" cy="44" r="3" fill={DESIGN.colors.primary}
                            animate={{ y: [0, 6, 0], opacity: [1, 0, 1] }}
                            transition={{ duration: 1, repeat: Infinity, delay: 0 }} />
                        <motion.circle cx="28" cy="46" r="2.5" fill={DESIGN.colors.primary}
                            animate={{ y: [0, 6, 0], opacity: [1, 0, 1] }}
                            transition={{ duration: 1, repeat: Infinity, delay: 0.3 }} />
                    </svg>
                </div>
            ),
            wet: (
                <div className="relative">
                    <svg width="48" height="48" viewBox="0 0 48 48">
                        <path d="M38 32c1.1 0 2-.9 2-2v-2c0-3.3-2.7-6-6-6h-2v-4c0-5.5-4.5-10-10-10s-10 4.5-10 10v4h-2c-3.3 0-6 2.7-6 6v2c0 1.1.9 2 2 2"
                            fill="#1e293b" stroke={weatherColor} strokeWidth="1.5" />
                        {[10, 20, 30, 38].map((x, i) => (
                            <motion.line key={i} x1={x} y1="36" x2={x} y2="46"
                                stroke={DESIGN.colors.primary} strokeWidth="3" strokeLinecap="round"
                                animate={{ y: [0, 4, 0] }}
                                transition={{ duration: 0.6, repeat: Infinity, delay: i * 0.15 }} />
                        ))}
                    </svg>
                </div>
            ),
            monsoon: (
                <motion.div
                    className="relative"
                    animate={{ x: [-2, 2, -2] }}
                    transition={{ duration: 0.3, repeat: Infinity }}
                >
                    <svg width="48" height="48" viewBox="0 0 48 48">
                        <path d="M38 28c1.1 0 2-.9 2-2v-2c0-3.3-2.7-6-6-6h-2v-4c0-5.5-4.5-10-10-10s-10 4.5-10 10v4h-2c-3.3 0-6 2.7-6 6v2c0 1.1.9 2 2 2"
                            fill="#0f172a" stroke={DESIGN.colors.danger} strokeWidth="2" />
                        {[8, 16, 24, 32, 40].map((x, i) => (
                            <motion.line key={i} x1={x} y1="32" x2={x - 4} y2="48"
                                stroke={DESIGN.colors.primary} strokeWidth="3" strokeLinecap="round"
                                animate={{ opacity: [0.4, 1, 0.4] }}
                                transition={{ duration: 0.4, repeat: Infinity, delay: i * 0.08 }} />
                        ))}
                    </svg>
                </motion.div>
            ),
        };
        return icons[weather.condition as keyof typeof icons] || icons.dry;
    };

    return (
        <div className="w-full h-full p-4">
            {/* Main Container - Single Unified Glass Panel */}
            <GlassPanel className="w-full h-full" glow={DESIGN.colors.primary}>
                <div className="h-full p-4 flex gap-4">

                    {/* Section 1: Weather & Environment */}
                    <div className="flex-[1.2] flex flex-col gap-3">
                        {/* Header */}
                        <div className="flex items-center gap-2 px-1">
                            <StatusDot color={weatherColor} />
                            <span className="text-[11px] font-semibold tracking-[0.25em] text-gray-400">ENVIRONMENT</span>
                        </div>

                        {/* Weather Display */}
                        <div className="flex-1 flex flex-col items-center justify-center gap-2">
                            <WeatherIcon />
                            <motion.div
                                className="text-sm font-bold tracking-wide"
                                style={{ color: weatherColor }}
                                animate={{ textShadow: [`0 0 10px ${weatherColor}`, `0 0 20px ${weatherColor}`, `0 0 10px ${weatherColor}`] }}
                                transition={{ duration: 2, repeat: Infinity }}
                            >
                                {weather.condition.toUpperCase()}
                            </motion.div>
                        </div>

                        {/* Track Wetness */}
                        <div className="space-y-1.5">
                            <div className="flex justify-between text-[10px] text-gray-500">
                                <span>Track Surface</span>
                                <span className="font-mono">{Math.round((weather.track_wetness || 0) * 100)}%</span>
                            </div>
                            <div className="h-1.5 bg-black/50 rounded-full overflow-hidden">
                                <motion.div
                                    className="h-full rounded-full"
                                    style={{ background: `linear-gradient(90deg, ${DESIGN.colors.primary}50, ${DESIGN.colors.primary})` }}
                                    initial={{ width: 0 }}
                                    animate={{ width: `${(weather.track_wetness || 0) * 100}%` }}
                                    transition={{ duration: 0.8 }}
                                />
                            </div>
                        </div>
                    </div>

                    {/* Divider */}
                    <div className="w-px bg-gradient-to-b from-transparent via-white/10 to-transparent" />

                    {/* Section 2: Tire Status */}
                    <div className="flex-[1.5] flex flex-col gap-3">
                        <div className="flex items-center gap-2 px-1">
                            <StatusDot color={tireColor} />
                            <span className="text-[11px] font-semibold tracking-[0.25em] text-gray-400">TYRE STATUS</span>
                        </div>

                        <div className="flex-1 flex items-center justify-center gap-4">
                            {/* Compound Badge */}
                            <motion.div
                                className="w-14 h-14 rounded-xl flex items-center justify-center text-xl font-black"
                                style={{
                                    background: compoundStyle.bg,
                                    color: compoundStyle.text,
                                    boxShadow: `0 0 25px ${compoundStyle.glow}60`
                                }}
                                whileHover={{ scale: 1.05 }}
                            >
                                {currentCompound[0]}
                            </motion.div>

                            {/* Health Ring */}
                            <ProgressRing progress={tireHealth} color={tireColor} size={70} strokeWidth={5}>
                                <DataValue value={`${Math.round(tireHealth)}`} label="" color={tireColor} size="md" />
                            </ProgressRing>
                        </div>

                        {/* Temperature */}
                        <div className="flex justify-center">
                            <div className="px-3 py-1 bg-black/30 rounded-full flex items-center gap-2">
                                <span className="text-[10px] text-gray-500">CORE</span>
                                <span className="text-sm font-mono text-white">{Math.round(tireModel?.temperature || 85)}°C</span>
                            </div>
                        </div>
                    </div>

                    {/* Divider */}
                    <div className="w-px bg-gradient-to-b from-transparent via-white/10 to-transparent" />

                    {/* Section 3: Strategy - Takes most space */}
                    <div className="flex-[3] flex flex-col gap-3">
                        <div className="flex items-center gap-2 px-1">
                            <StatusDot color={DESIGN.colors.primary} />
                            <span className="text-[11px] font-semibold tracking-[0.25em] text-gray-400">RACE STRATEGY</span>
                        </div>

                        {bestStrategy ? (
                            <div className="flex-1 flex flex-col justify-center gap-3">
                                {/* Strategy Header */}
                                <div className="flex items-baseline gap-4">
                                    <DataValue
                                        value={bestStrategy.stops}
                                        label="STOPS"
                                        color={DESIGN.colors.primary}
                                        size="lg"
                                    />
                                    <div className="flex-1" />
                                    <div className="text-right">
                                        <div className="text-xl font-mono text-white">
                                            {Math.floor(bestStrategy.total_time / 60)}:{String(Math.floor(bestStrategy.total_time % 60)).padStart(2, '0')}
                                        </div>
                                        <div className="text-[9px] text-gray-500 tracking-wider">PROJECTED TIME</div>
                                    </div>
                                </div>

                                {/* Strategy Timeline */}
                                <div className="relative h-12 bg-black/40 rounded-xl overflow-hidden border border-white/5">
                                    {bestStrategy.stops > 0 ? (
                                        <>
                                            {/* First Stint */}
                                            <motion.div
                                                className="absolute left-0 top-0 h-full flex items-center justify-center font-bold text-xs"
                                                style={{
                                                    width: `${Math.max(20, (bestStrategy.pit_lap / 50) * 100)}%`,
                                                    background: compoundStyles[bestStrategy.start_compound]?.bg,
                                                    color: compoundStyles[bestStrategy.start_compound]?.text,
                                                }}
                                                initial={{ scaleX: 0, originX: 0 }}
                                                animate={{ scaleX: 1 }}
                                                transition={{ duration: 0.8, delay: 0.2 }}
                                            >
                                                {bestStrategy.start_compound}
                                            </motion.div>

                                            {/* Pit Stop Divider */}
                                            <motion.div
                                                className="absolute top-0 h-full w-1 z-10"
                                                style={{
                                                    left: `${(bestStrategy.pit_lap / 50) * 100}%`,
                                                    background: DESIGN.colors.primary,
                                                    boxShadow: `0 0 10px ${DESIGN.colors.primary}`
                                                }}
                                                animate={{ opacity: [0.5, 1, 0.5] }}
                                                transition={{ duration: 1.5, repeat: Infinity }}
                                            />

                                            {/* Second Stint */}
                                            <motion.div
                                                className="absolute right-0 top-0 h-full flex items-center justify-center font-bold text-xs"
                                                style={{
                                                    width: `${Math.max(20, ((50 - bestStrategy.pit_lap) / 50) * 100)}%`,
                                                    background: compoundStyles[bestStrategy.next_compound]?.bg,
                                                    color: compoundStyles[bestStrategy.next_compound]?.text,
                                                }}
                                                initial={{ scaleX: 0, originX: 1 }}
                                                animate={{ scaleX: 1 }}
                                                transition={{ duration: 0.8, delay: 0.4 }}
                                            >
                                                {bestStrategy.next_compound}
                                            </motion.div>
                                        </>
                                    ) : (
                                        <motion.div
                                            className="h-full flex items-center justify-center font-bold"
                                            style={{
                                                background: compoundStyles[bestStrategy.start_compound]?.bg,
                                                color: compoundStyles[bestStrategy.start_compound]?.text,
                                            }}
                                            initial={{ scaleX: 0 }}
                                            animate={{ scaleX: 1 }}
                                            transition={{ duration: 1 }}
                                        >
                                            NO STOP — {bestStrategy.start_compound} TO FINISH
                                        </motion.div>
                                    )}
                                </div>

                                {/* Pit Window Info */}
                                <div className="flex items-center justify-between">
                                    <div className="flex items-center gap-2">
                                        {bestStrategy.stops > 0 ? (
                                            <>
                                                <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500/20 to-cyan-500/5 
                                                                border border-cyan-500/30 flex items-center justify-center">
                                                    <span className="text-cyan-400 font-bold text-sm">P</span>
                                                </div>
                                                <div>
                                                    <div className="text-white font-semibold text-sm">LAP {bestStrategy.pit_lap}</div>
                                                    <div className="text-[9px] text-gray-500">OPTIMAL WINDOW</div>
                                                </div>
                                            </>
                                        ) : (
                                            <div className="text-sm text-green-400 font-medium">✓ No Pit Required</div>
                                        )}
                                    </div>

                                    {bestStrategy.stops > 0 && (
                                        <div className="text-right">
                                            <div className="text-2xl font-black text-white tabular-nums">
                                                {Math.max(0, bestStrategy.pit_lap - telemetry.lap)}
                                            </div>
                                            <div className="text-[9px] text-cyan-400 tracking-wider">LAPS TO GO</div>
                                        </div>
                                    )}
                                </div>
                            </div>
                        ) : (
                            <div className="flex-1 flex items-center justify-center">
                                <motion.div
                                    className="text-gray-500 text-sm flex items-center gap-2"
                                    animate={{ opacity: [0.5, 1, 0.5] }}
                                    transition={{ duration: 2, repeat: Infinity }}
                                >
                                    <div className="w-4 h-4 border-2 border-cyan-500/50 border-t-cyan-500 rounded-full animate-spin" />
                                    Analyzing Strategy...
                                </motion.div>
                            </div>
                        )}
                    </div>
                </div>
            </GlassPanel>
        </div>
    );
};

export default StrategyDeck;
