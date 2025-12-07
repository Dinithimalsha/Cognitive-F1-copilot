"use client";

import React from 'react';
import { motion } from 'framer-motion';
import MiniGauge from '../telemetry/MiniGauge';
import DeltaBar from '../telemetry/DeltaBar';
import PowerUnitPanel from '../telemetry/PowerUnitPanel';

/**
 * RaceEngineerDashboard - Comprehensive telemetry display
 * 
 * Features:
 * - Full F1 race engineer data layout
 * - Zero wasted space design
 * - 2050 futuristic aesthetics
 * - All data at a glance
 */

interface RaceEngineerDashboardProps {
    telemetry: {
        lap: number;
        position: number;
        speed: number;
        rpm: number;
        gear: number;
        throttle: number;
        brake: number;
        drs: boolean;
        ers: number;
        gap_to_rival?: number;
        lap_time?: number;
        tires: {
            fl: number;
            fr: number;
            rl: number;
            rr: number;
        };
        weather?: {
            condition: string;
            track_wetness: number;
            rain_intensity: number;
        };
        ai_perception?: {
            tire_model?: {
                compound: string;
                wear: number;
                temperature: number;
            };
            strategy?: Array<{
                stops: number;
                total_time: number;
                pit_lap: number;
                start_compound: string;
                next_compound: string;
            }>;
            overtake_probability?: number;
        };
    };
}

// Design System Colors
const COLORS = {
    primary: '#00f0ff',
    success: '#22c55e',
    warning: '#facc15',
    danger: '#ef4444',
    purple: '#a855f7',
    pink: '#ec4899',
};

// Compound styles
const COMPOUND_COLORS: Record<string, { bg: string; text: string }> = {
    SOFT: { bg: '#dc2626', text: '#fff' },
    MEDIUM: { bg: '#fbbf24', text: '#000' },
    HARD: { bg: '#e5e5e5', text: '#000' },
    INTERMEDIATE: { bg: '#22c55e', text: '#000' },
    WET: { bg: '#3b82f6', text: '#fff' },
};

// Status Dot Component
const StatusDot: React.FC<{ color: string; pulse?: boolean }> = ({ color, pulse = true }) => (
    <motion.div
        className="w-1.5 h-1.5 rounded-full"
        style={{ backgroundColor: color, boxShadow: `0 0 6px ${color}` }}
        animate={pulse ? { opacity: [0.6, 1, 0.6] } : {}}
        transition={{ duration: 2, repeat: Infinity }}
    />
);

// Section Header
const SectionHeader: React.FC<{ title: string; color?: string }> = ({ title, color = COLORS.primary }) => (
    <div className="flex items-center gap-2 mb-2">
        <StatusDot color={color} />
        <span className="text-[10px] font-semibold tracking-[0.2em] text-gray-500 uppercase">{title}</span>
    </div>
);

// Glass Panel Container
const GlassPanel: React.FC<{ children: React.ReactNode; className?: string }> = ({ children, className = '' }) => (
    <div className={`relative rounded-xl overflow-hidden ${className}`}
        style={{
            background: 'rgba(10, 10, 15, 0.9)',
            backdropFilter: 'blur(20px)',
            border: '1px solid rgba(255,255,255,0.06)',
        }}
    >
        <div className="absolute top-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-white/10 to-transparent" />
        {children}
    </div>
);

// Tire Widget
const TireWidget: React.FC<{
    position: string;
    temp: number;
    wear?: number;
    compound?: string;
}> = ({ position, temp, wear = 100, compound = 'S' }) => {
    const tempColor = temp > 105 ? COLORS.danger : temp > 95 ? COLORS.warning : COLORS.success;
    const wearColor = wear > 60 ? COLORS.success : wear > 30 ? COLORS.warning : COLORS.danger;

    return (
        <div className="flex flex-col items-center p-2 bg-black/30 rounded-lg">
            <span className="text-[9px] text-gray-500 mb-1">{position}</span>
            <div className="relative w-10 h-10">
                <svg className="w-full h-full -rotate-90">
                    <circle cx="20" cy="20" r="16" fill="none" stroke="rgba(255,255,255,0.1)" strokeWidth="3" />
                    <motion.circle
                        cx="20" cy="20" r="16"
                        fill="none"
                        stroke={wearColor}
                        strokeWidth="3"
                        strokeLinecap="round"
                        strokeDasharray={2 * Math.PI * 16}
                        animate={{ strokeDashoffset: 2 * Math.PI * 16 * (1 - wear / 100) }}
                        transition={{ duration: 0.5 }}
                        style={{ filter: `drop-shadow(0 0 4px ${wearColor})` }}
                    />
                </svg>
                <div className="absolute inset-0 flex items-center justify-center">
                    <span className="text-xs font-bold" style={{ color: wearColor }}>{Math.round(wear)}%</span>
                </div>
            </div>
            <span className="text-xs font-mono mt-1" style={{ color: tempColor }}>{Math.round(temp)}°</span>
        </div>
    );
};

const RaceEngineerDashboard: React.FC<RaceEngineerDashboardProps> = ({ telemetry }) => {
    const tireModel = telemetry.ai_perception?.tire_model;
    const strategy = telemetry.ai_perception?.strategy?.[0];
    const weather = telemetry.weather || { condition: 'dry', track_wetness: 0, rain_intensity: 0 };

    const compound = tireModel?.compound || 'SOFT';
    const compoundStyle = COMPOUND_COLORS[compound] || COMPOUND_COLORS.SOFT;
    const tireWear = tireModel ? Math.max(0, 100 - (tireModel.wear * 100)) : 100;

    // Calculate delta (mock for now)
    const delta = (telemetry.gap_to_rival || 0) * -1;

    // Weather icon
    const weatherIcon = weather.condition === 'dry' ? '☀️' :
        weather.condition === 'damp' ? '🌥️' :
            weather.condition === 'wet' ? '🌧️' : '⛈️';

    return (
        <div className="w-full h-full p-2">
            <GlassPanel className="h-full">
                <div className="h-full grid grid-rows-[auto_1fr] gap-2 p-3">

                    {/* Top Bar: Key Metrics */}
                    <div className="flex items-center justify-between gap-4 px-2 py-1 bg-black/40 rounded-lg">
                        {/* Position */}
                        <div className="flex items-center gap-2">
                            <span className="text-3xl font-black text-white">P{telemetry.position}</span>
                            <div className="h-8 w-px bg-white/10" />
                        </div>

                        {/* Lap */}
                        <div className="flex flex-col items-center">
                            <span className="text-[9px] text-gray-500">LAP</span>
                            <span className="text-lg font-bold text-white">{telemetry.lap}/50</span>
                        </div>

                        {/* Delta */}
                        <div className="flex-1 max-w-[150px]">
                            <DeltaBar delta={delta} size="sm" showBar={false} />
                        </div>

                        {/* ERS */}
                        <div className="flex items-center gap-2">
                            <span className="text-[9px] text-gray-500">ERS</span>
                            <div className="w-16 h-2 bg-black/50 rounded-full overflow-hidden">
                                <motion.div
                                    className="h-full rounded-full bg-gradient-to-r from-cyan-600 to-cyan-400"
                                    animate={{ width: `${telemetry.ers}%` }}
                                    transition={{ duration: 0.3 }}
                                />
                            </div>
                            <span className="text-xs font-mono text-cyan-400">{Math.round(telemetry.ers)}%</span>
                        </div>

                        {/* Weather */}
                        <div className="flex items-center gap-2 px-3 py-1 bg-black/30 rounded-lg">
                            <span className="text-lg">{weatherIcon}</span>
                            <span className="text-xs font-medium text-gray-300 uppercase">{weather.condition}</span>
                        </div>
                    </div>

                    {/* Main Content Grid */}
                    <div className="grid grid-cols-12 gap-3 min-h-0">

                        {/* Left Column: Telemetry */}
                        <div className="col-span-3 flex flex-col gap-2">
                            <SectionHeader title="TELEMETRY" color={COLORS.primary} />

                            {/* Speed */}
                            <div className="bg-black/30 rounded-lg p-3 flex flex-col items-center">
                                <span className="text-5xl font-black text-white tabular-nums">
                                    {Math.round(telemetry.speed)}
                                </span>
                                <span className="text-[10px] text-gray-500">KM/H</span>
                            </div>

                            {/* RPM & Gear Row */}
                            <div className="grid grid-cols-2 gap-2">
                                <div className="bg-black/30 rounded-lg p-2 text-center">
                                    <span className="text-[9px] text-gray-500 block">RPM</span>
                                    <span className="text-lg font-bold text-amber-400 tabular-nums">
                                        {Math.round(telemetry.rpm).toLocaleString()}
                                    </span>
                                </div>
                                <div className="bg-black/30 rounded-lg p-2 text-center">
                                    <span className="text-[9px] text-gray-500 block">GEAR</span>
                                    <span className="text-2xl font-black text-white">{telemetry.gear}</span>
                                </div>
                            </div>

                            {/* Throttle/Brake Bars */}
                            <div className="space-y-2">
                                <div>
                                    <div className="flex justify-between text-[9px] text-gray-500 mb-1">
                                        <span>THROTTLE</span>
                                        <span className="font-mono text-green-400">{Math.round(telemetry.throttle * 100)}%</span>
                                    </div>
                                    <div className="h-2 bg-black/50 rounded-full overflow-hidden">
                                        <motion.div
                                            className="h-full rounded-full bg-gradient-to-r from-green-600 to-green-400"
                                            style={{ boxShadow: '0 0 8px rgba(34,197,94,0.5)' }}
                                            animate={{ width: `${telemetry.throttle * 100}%` }}
                                            transition={{ duration: 0.1 }}
                                        />
                                    </div>
                                </div>
                                <div>
                                    <div className="flex justify-between text-[9px] text-gray-500 mb-1">
                                        <span>BRAKE</span>
                                        <span className="font-mono text-red-400">{Math.round(telemetry.brake * 100)}%</span>
                                    </div>
                                    <div className="h-2 bg-black/50 rounded-full overflow-hidden">
                                        <motion.div
                                            className="h-full rounded-full bg-gradient-to-r from-red-600 to-red-400"
                                            style={{ boxShadow: '0 0 8px rgba(239,68,68,0.5)' }}
                                            animate={{ width: `${telemetry.brake * 100}%` }}
                                            transition={{ duration: 0.1 }}
                                        />
                                    </div>
                                </div>
                            </div>

                            {/* DRS Status */}
                            <div className={`p-2 rounded-lg text-center font-bold text-sm ${telemetry.drs
                                    ? 'bg-green-500/20 text-green-400 border border-green-500/30'
                                    : 'bg-gray-800/50 text-gray-500 border border-gray-700/30'
                                }`}>
                                DRS {telemetry.drs ? 'OPEN' : 'CLOSED'}
                            </div>
                        </div>

                        {/* Center: Strategy & Power */}
                        <div className="col-span-6 flex flex-col gap-2">
                            <SectionHeader title="STRATEGY & POWER" color={COLORS.purple} />

                            {/* Strategy Timeline */}
                            <div className="bg-black/30 rounded-lg p-3">
                                <div className="flex justify-between items-center mb-2">
                                    <span className="text-sm text-white font-medium">
                                        {strategy ? `${strategy.stops} STOP${strategy.stops !== 1 ? 'S' : ''}` : 'CALCULATING...'}
                                    </span>
                                    {strategy && (
                                        <span className="text-xs font-mono text-gray-400">
                                            {Math.floor(strategy.total_time / 60)}:{String(Math.floor(strategy.total_time % 60)).padStart(2, '0')}
                                        </span>
                                    )}
                                </div>

                                {strategy && (
                                    <>
                                        <div className="h-8 bg-black/50 rounded-lg overflow-hidden flex">
                                            {strategy.stops > 0 ? (
                                                <>
                                                    <motion.div
                                                        className="h-full flex items-center justify-center text-xs font-bold"
                                                        style={{
                                                            width: `${Math.max(20, (strategy.pit_lap / 50) * 100)}%`,
                                                            background: COMPOUND_COLORS[strategy.start_compound]?.bg || '#333',
                                                            color: COMPOUND_COLORS[strategy.start_compound]?.text || '#fff',
                                                        }}
                                                        initial={{ scaleX: 0, originX: 0 }}
                                                        animate={{ scaleX: 1 }}
                                                        transition={{ duration: 0.8 }}
                                                    >
                                                        {strategy.start_compound}
                                                    </motion.div>
                                                    <motion.div
                                                        className="w-1 h-full bg-cyan-400"
                                                        animate={{ opacity: [0.5, 1, 0.5] }}
                                                        transition={{ duration: 1, repeat: Infinity }}
                                                    />
                                                    <motion.div
                                                        className="h-full flex-1 flex items-center justify-center text-xs font-bold"
                                                        style={{
                                                            background: COMPOUND_COLORS[strategy.next_compound]?.bg || '#333',
                                                            color: COMPOUND_COLORS[strategy.next_compound]?.text || '#fff',
                                                        }}
                                                        initial={{ scaleX: 0, originX: 1 }}
                                                        animate={{ scaleX: 1 }}
                                                        transition={{ duration: 0.8, delay: 0.2 }}
                                                    >
                                                        {strategy.next_compound}
                                                    </motion.div>
                                                </>
                                            ) : (
                                                <motion.div
                                                    className="h-full w-full flex items-center justify-center text-xs font-bold"
                                                    style={{
                                                        background: COMPOUND_COLORS[strategy.start_compound]?.bg || '#333',
                                                        color: COMPOUND_COLORS[strategy.start_compound]?.text || '#fff',
                                                    }}
                                                >
                                                    NO STOP — {strategy.start_compound}
                                                </motion.div>
                                            )}
                                        </div>

                                        {strategy.stops > 0 && (
                                            <div className="flex justify-between mt-2 text-[10px] text-gray-400">
                                                <span>PIT LAP: <span className="text-white font-bold">{strategy.pit_lap}</span></span>
                                                <span>LAPS TO PIT: <span className="text-cyan-400 font-bold">{Math.max(0, strategy.pit_lap - telemetry.lap)}</span></span>
                                            </div>
                                        )}
                                    </>
                                )}
                            </div>

                            {/* Power Unit */}
                            <PowerUnitPanel
                                ersPercent={telemetry.ers}
                                fuelPercent={50 - (telemetry.lap * 0.8)}
                                engineMode="balanced"
                            />

                            {/* Gap Analysis */}
                            <div className="grid grid-cols-2 gap-2">
                                <div className="bg-black/30 rounded-lg p-2">
                                    <div className="flex justify-between items-center">
                                        <span className="text-[9px] text-gray-500">GAP TO P{Math.max(1, telemetry.position - 1)}</span>
                                        <span className="text-sm font-mono text-red-400">
                                            +{(Math.abs(telemetry.gap_to_rival || 0) + Math.random() * 0.5).toFixed(3)}s
                                        </span>
                                    </div>
                                </div>
                                <div className="bg-black/30 rounded-lg p-2">
                                    <div className="flex justify-between items-center">
                                        <span className="text-[9px] text-gray-500">GAP TO P{telemetry.position + 1}</span>
                                        <span className="text-sm font-mono text-green-400">
                                            -{(Math.abs(telemetry.gap_to_rival || 0) * 2 + Math.random() * 0.5).toFixed(3)}s
                                        </span>
                                    </div>
                                </div>
                            </div>
                        </div>

                        {/* Right Column: Tires */}
                        <div className="col-span-3 flex flex-col gap-2">
                            <SectionHeader title="TYRE STATUS" color={COLORS.danger} />

                            {/* Compound Badge */}
                            <div className="flex justify-center">
                                <motion.div
                                    className="px-4 py-2 rounded-lg font-bold text-sm"
                                    style={{
                                        background: compoundStyle.bg,
                                        color: compoundStyle.text,
                                        boxShadow: `0 0 20px ${compoundStyle.bg}40`
                                    }}
                                    whileHover={{ scale: 1.05 }}
                                >
                                    {compound}
                                </motion.div>
                            </div>

                            {/* Tire Grid */}
                            <div className="grid grid-cols-2 gap-2">
                                <TireWidget position="FL" temp={telemetry.tires.fl} wear={tireWear} />
                                <TireWidget position="FR" temp={telemetry.tires.fr} wear={tireWear - 2} />
                                <TireWidget position="RL" temp={telemetry.tires.rl} wear={tireWear + 1} />
                                <TireWidget position="RR" temp={telemetry.tires.rr} wear={tireWear - 1} />
                            </div>

                            {/* Tire Stats */}
                            <div className="bg-black/30 rounded-lg p-2 text-center">
                                <span className="text-[9px] text-gray-500 block">EST. TYRE LIFE</span>
                                <span className="text-lg font-bold" style={{
                                    color: tireWear > 60 ? COLORS.success : tireWear > 30 ? COLORS.warning : COLORS.danger
                                }}>
                                    {Math.max(0, Math.round(tireWear / 10))} LAPS
                                </span>
                            </div>

                            {/* Overtake Probability */}
                            <div className="bg-black/30 rounded-lg p-2">
                                <div className="flex justify-between items-center mb-1">
                                    <span className="text-[9px] text-gray-500">OVERTAKE PROB</span>
                                    <span className="text-sm font-bold text-purple-400">
                                        {Math.round((telemetry.ai_perception?.overtake_probability || 0) * 100)}%
                                    </span>
                                </div>
                                <div className="h-1.5 bg-black/50 rounded-full overflow-hidden">
                                    <motion.div
                                        className="h-full rounded-full bg-gradient-to-r from-purple-600 to-purple-400"
                                        animate={{ width: `${(telemetry.ai_perception?.overtake_probability || 0) * 100}%` }}
                                        transition={{ duration: 0.3 }}
                                    />
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </GlassPanel>
        </div>
    );
};

export default RaceEngineerDashboard;
