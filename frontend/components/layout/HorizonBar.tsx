"use client";

import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/**
 * HorizonBar - Zone A: The "North Star" for the engineer
 * 
 * Features:
 * - Session Clock & Lap Counter (left)
 * - Weather Radar & Track Temperature (center)
 * - Flag Status with color flood (right)
 */

interface HorizonBarProps {
    lap?: number;
    totalLaps?: number;
    trackTemp?: number;
    airTemp?: number;
    weather?: 'dry' | 'damp' | 'wet' | 'monsoon';
    flagStatus?: 'green' | 'yellow' | 'red' | 'vsc' | 'sc';
    sessionTime?: number; // seconds
}

// Color System: The Neural Cockpit
const COLORS = {
    void: '#000000',
    chassis: '#0a0a0f',
    glass: 'rgba(30,41,59,0.6)',
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
    titaniumWhite: '#ffffff',
};

const FLAG_COLORS = {
    green: COLORS.thermalGreen,
    yellow: '#ffcc00',
    red: COLORS.crimsonLaser,
    vsc: '#ffcc00',
    sc: '#ffcc00',
};

const FLAG_LABELS = {
    green: 'CLEAR',
    yellow: 'YELLOW FLAG',
    red: 'RED FLAG',
    vsc: 'VSC DEPLOYED',
    sc: 'SAFETY CAR',
};

// Weather Radar Icon
const WeatherRadar: React.FC<{ condition: string }> = ({ condition }) => {
    const getIcon = () => {
        switch (condition) {
            case 'dry':
                return (
                    <motion.div
                        className="w-6 h-6 rounded-full bg-gradient-to-br from-yellow-300 to-orange-500"
                        animate={{ scale: [1, 1.1, 1], opacity: [0.8, 1, 0.8] }}
                        transition={{ duration: 3, repeat: Infinity }}
                        style={{ boxShadow: '0 0 20px rgba(255,200,0,0.5)' }}
                    />
                );
            case 'damp':
                return (
                    <motion.div className="relative">
                        <div className="w-6 h-4 bg-gradient-to-br from-gray-400 to-gray-600 rounded-full" />
                        <motion.div
                            className="absolute -bottom-1 left-1 w-1 h-2 bg-cyan-400 rounded-full"
                            animate={{ y: [0, 4, 0], opacity: [1, 0, 1] }}
                            transition={{ duration: 1, repeat: Infinity }}
                        />
                    </motion.div>
                );
            case 'wet':
                return (
                    <div className="relative">
                        <div className="w-6 h-4 bg-gradient-to-br from-gray-500 to-gray-700 rounded-full" />
                        {[0, 1, 2].map((i) => (
                            <motion.div
                                key={i}
                                className="absolute w-0.5 h-3 bg-cyan-400 rounded-full"
                                style={{ left: 4 + i * 6, top: 8 }}
                                animate={{ y: [0, 6, 0], opacity: [1, 0, 1] }}
                                transition={{ duration: 0.6, repeat: Infinity, delay: i * 0.2 }}
                            />
                        ))}
                    </div>
                );
            case 'monsoon':
                return (
                    <motion.div
                        className="relative"
                        animate={{ x: [-1, 1, -1] }}
                        transition={{ duration: 0.2, repeat: Infinity }}
                    >
                        <div className="w-7 h-5 bg-gradient-to-br from-gray-700 to-gray-900 rounded-full border border-cyan-500/50" />
                        {[0, 1, 2, 3].map((i) => (
                            <motion.div
                                key={i}
                                className="absolute w-0.5 h-4 bg-cyan-400 rounded-full"
                                style={{ left: 2 + i * 5, top: 10, transform: 'rotate(-15deg)' }}
                                animate={{ y: [0, 8, 0], opacity: [1, 0, 1] }}
                                transition={{ duration: 0.4, repeat: Infinity, delay: i * 0.1 }}
                            />
                        ))}
                    </motion.div>
                );
            default:
                return null;
        }
    };

    return (
        <div className="flex items-center gap-2">
            {getIcon()}
            <span className="text-xs font-medium text-titanium-grey uppercase tracking-wider">
                {condition}
            </span>
        </div>
    );
};

// Track Temperature Display with color coding
const TrackTemperature: React.FC<{ temp: number }> = ({ temp }) => {
    // Cold: <25°C (icy blue), Normal: 25-40°C (white), Hot: >40°C (orange)
    const color = temp < 25 ? '#60a5fa' : temp > 40 ? COLORS.tungstenOrange : COLORS.titaniumWhite;

    return (
        <div className="flex flex-col items-center">
            <span className="text-[9px] text-titanium-grey tracking-wider">TRACK</span>
            <motion.span
                className="text-lg font-bold tabular-nums font-rajdhani"
                style={{ color, textShadow: `0 0 10px ${color}40` }}
            >
                {temp}°C
            </motion.span>
        </div>
    );
};

// Session Clock
const SessionClock: React.FC<{ seconds: number }> = ({ seconds }) => {
    const hours = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    const secs = seconds % 60;

    return (
        <div className="flex items-baseline gap-1 font-rajdhani tabular-nums">
            <span className="text-2xl font-bold text-titanium-white">
                {String(hours).padStart(2, '0')}:{String(mins).padStart(2, '0')}
            </span>
            <span className="text-lg text-titanium-grey">
                :{String(secs).padStart(2, '0')}
            </span>
        </div>
    );
};

const HorizonBar: React.FC<HorizonBarProps> = ({
    lap = 1,
    totalLaps = 50,
    trackTemp = 35,
    airTemp = 28,
    weather = 'dry',
    flagStatus = 'green',
    sessionTime = 0,
}) => {
    const [currentTime, setCurrentTime] = useState(sessionTime);

    // Simulate running clock
    useEffect(() => {
        const interval = setInterval(() => {
            setCurrentTime(prev => prev + 1);
        }, 1000);
        return () => clearInterval(interval);
    }, []);

    const flagColor = FLAG_COLORS[flagStatus];
    const isAlert = flagStatus !== 'green';

    return (
        <motion.div
            className="w-full h-14 relative z-50 overflow-hidden"
            initial={{ y: -100 }}
            animate={{ y: 0 }}
            transition={{ duration: 0.8, ease: "easeOut" }}
        >
            {/* Flag Flood Background (for Yellow/Red/VSC/SC) */}
            <AnimatePresence>
                {isAlert && (
                    <motion.div
                        className="absolute inset-0"
                        style={{ backgroundColor: flagColor }}
                        initial={{ opacity: 0 }}
                        animate={{ opacity: [0.15, 0.25, 0.15] }}
                        exit={{ opacity: 0 }}
                        transition={{ duration: 0.5, repeat: Infinity }}
                    />
                )}
            </AnimatePresence>

            {/* Main Bar */}
            <div
                className="h-full flex items-center justify-between px-6 border-b"
                style={{
                    background: 'linear-gradient(180deg, rgba(10,10,15,0.95) 0%, rgba(10,10,15,0.8) 100%)',
                    borderColor: isAlert ? flagColor : 'rgba(255,255,255,0.05)',
                    backdropFilter: 'blur(20px)',
                }}
            >
                {/* Left: Session Context */}
                <div className="flex items-center gap-6">
                    {/* Session Clock */}
                    <SessionClock seconds={currentTime} />

                    {/* Divider */}
                    <div className="w-px h-8 bg-gradient-to-b from-transparent via-white/20 to-transparent" />

                    {/* Lap Counter */}
                    <div className="flex items-baseline gap-2">
                        <span className="text-[10px] text-titanium-grey tracking-widest">LAP</span>
                        <span className="text-2xl font-bold font-rajdhani text-titanium-white tabular-nums">{lap}</span>
                        <span className="text-lg text-titanium-grey font-rajdhani">/{totalLaps}</span>
                    </div>
                </div>

                {/* Center: Environmental State */}
                <div className="flex items-center gap-8">
                    {/* Weather Radar */}
                    <WeatherRadar condition={weather} />

                    {/* Divider */}
                    <div className="w-px h-6 bg-white/10" />

                    {/* Track Temperature */}
                    <TrackTemperature temp={trackTemp} />

                    {/* Divider */}
                    <div className="w-px h-6 bg-white/10" />

                    {/* Air Temperature */}
                    <div className="flex flex-col items-center">
                        <span className="text-[9px] text-titanium-grey tracking-wider">AIR</span>
                        <span className="text-lg font-bold tabular-nums font-rajdhani text-titanium-grey">
                            {airTemp}°C
                        </span>
                    </div>
                </div>

                {/* Right: Race Control / Flag Status */}
                <div className="flex items-center gap-4">
                    <motion.div
                        className="flex items-center gap-3 px-4 py-1.5 rounded"
                        style={{
                            backgroundColor: `${flagColor}20`,
                            border: `1px solid ${flagColor}50`,
                        }}
                        animate={isAlert ? {
                            boxShadow: [`0 0 0px ${flagColor}`, `0 0 20px ${flagColor}`, `0 0 0px ${flagColor}`]
                        } : {}}
                        transition={{ duration: 0.5, repeat: Infinity }}
                    >
                        {/* Flag Indicator */}
                        <motion.div
                            className="w-3 h-3 rounded-full"
                            style={{ backgroundColor: flagColor }}
                            animate={isAlert ? { scale: [1, 1.3, 1] } : {}}
                            transition={{ duration: 0.5, repeat: Infinity }}
                        />
                        <span
                            className="text-xs font-bold tracking-wider"
                            style={{ color: flagColor }}
                        >
                            {FLAG_LABELS[flagStatus]}
                        </span>
                    </motion.div>
                </div>
            </div>

            {/* Bottom Highlight Line */}
            <div className="absolute bottom-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-synapse-cyan/30 to-transparent" />
        </motion.div>
    );
};

export default HorizonBar;
