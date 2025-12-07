"use client";

import React, { useState, useEffect, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import HorizonBar from '@/components/layout/HorizonBar';
import NeuralCore from '@/components/neural/NeuralCore';
import PhysicsWing from '@/components/neural/PhysicsWing';
import StrategistWing from '@/components/neural/StrategistWing';
import CommandDeck from '@/components/layout/CommandDeck';
import CompactHealthBar from '@/components/reliability/CompactHealthBar';
import { useTelemetry } from '@/app/hooks/useTelemetry';

/**
 * NeuralTrackInterface - The Neural Cockpit (2050 Vision - Engineering Edition)
 * 
 * Context-Aware Layouts:
 * - Straight Line Mode: Strategy panel expands, historical data visible
 * - Cornering Mode: G-Force, Brake, Tyre Temp modules increase prominence
 * 
 * Haptic Visuals:
 * - Camera Shake on critical alerts
 * - Border flashes for warnings
 */

export default function NeuralTrackInterface() {
    const { telemetry, isConnected } = useTelemetry();
    const [isMounted, setIsMounted] = useState(false);
    const [fontSlant, setFontSlant] = useState(0);
    const [contextMode, setContextMode] = useState<'straight' | 'corner'>('straight');
    const [criticalAlert, setCriticalAlert] = useState(false);
    const [mgukEnergy, setMgukEnergy] = useState(0);
    const [rideHeightHistory, setRideHeightHistory] = useState({
        fl: Array(20).fill(25),
        fr: Array(20).fill(25),
        rl: Array(20).fill(22),
        rr: Array(20).fill(22),
    });

    // Mount effect - prevents hydration errors
    useEffect(() => {
        setIsMounted(true);
    }, []);

    // Speed-reactive font slant (Kinetic Typography)
    useEffect(() => {
        setFontSlant(telemetry.speed > 200 ? -12 : 0);
    }, [telemetry.speed]);

    // Apply font slant to root
    useEffect(() => {
        document.documentElement.style.setProperty('--font-slant', String(fontSlant));
    }, [fontSlant]);

    // Context-Aware Layout Detection
    useEffect(() => {
        const isCorner = telemetry.brake > 0.4 || Math.abs(telemetry.speed) < 150;
        setContextMode(isCorner ? 'corner' : 'straight');
    }, [telemetry.brake, telemetry.speed]);

    // Simulate ride height data and MGU-K energy
    useEffect(() => {
        const interval = setInterval(() => {
            setRideHeightHistory(prev => ({
                fl: [...prev.fl.slice(1), 20 + Math.random() * 15],
                fr: [...prev.fr.slice(1), 20 + Math.random() * 15],
                rl: [...prev.rl.slice(1), 18 + Math.random() * 12],
                rr: [...prev.rr.slice(1), 18 + Math.random() * 12],
            }));

            // MGU-K energy accumulates during deploy, resets on new lap
            setMgukEnergy(prev => {
                const deployRate = telemetry.throttle > 0.5 ? 0.05 : 0;
                const harvestRate = telemetry.brake > 0.3 ? 0.02 : 0;
                const newEnergy = Math.min(4, Math.max(0, prev + deployRate - harvestRate));
                if (prev > 3.8 && telemetry.lap > 0) return 0;
                return newEnergy;
            });
        }, 200);
        return () => clearInterval(interval);
    }, [telemetry.throttle, telemetry.brake, telemetry.lap]);

    // Critical Alert Handler
    const triggerCriticalAlert = useCallback(() => {
        setCriticalAlert(true);
        setTimeout(() => setCriticalAlert(false), 500);
    }, []);

    // Check for critical conditions
    useEffect(() => {
        const hasOverheat = telemetry.tires.fl > 115 || telemetry.tires.fr > 115 ||
            telemetry.tires.rl > 115 || telemetry.tires.rr > 115;
        if (hasOverheat) {
            triggerCriticalAlert();
        }
    }, [telemetry.tires, triggerCriticalAlert]);

    // Derive tire data with surface/carcass separation
    const tireData = {
        fl: { surfaceTemp: telemetry.tires.fl, carcassTemp: telemetry.tires.fl - 8 + Math.random() * 5, wear: 85 - telemetry.lap * 0.8 },
        fr: { surfaceTemp: telemetry.tires.fr, carcassTemp: telemetry.tires.fr - 6 + Math.random() * 5, wear: 83 - telemetry.lap * 0.9 },
        rl: { surfaceTemp: telemetry.tires.rl, carcassTemp: telemetry.tires.rl - 7 + Math.random() * 4, wear: 86 - telemetry.lap * 0.7 },
        rr: { surfaceTemp: telemetry.tires.rr, carcassTemp: telemetry.tires.rr - 9 + Math.random() * 6, wear: 84 - telemetry.lap * 0.85 },
    };

    // Derive strategy
    const strategy = (telemetry.ai_perception as any)?.strategy?.[0] || {
        stops: 1,
        pit_lap: 22,
        start_compound: 'SOFT',
        next_compound: 'MEDIUM',
    };

    // ERS mode based on inputs
    const ersMode = telemetry.brake > 0.3 ? 'harvest' : telemetry.throttle > 0.5 ? 'deploy' : 'balanced';

    // G-Force calculation
    const gForce = {
        lateral: (Math.random() - 0.5) * 4,
        longitudinal: telemetry.brake * 4 - telemetry.throttle * 2,
    };

    // Temperature delta data
    const temps = {
        engine: { current: 105 + Math.random() * 5, limit: 120 },
        ers: { current: 45 + Math.random() * 10, limit: 60 },
        brakeFL: { current: telemetry.tires.fl + 200 + Math.random() * 50, limit: 450 },
        brakeFR: { current: telemetry.tires.fr + 210 + Math.random() * 50, limit: 450 },
        brakeRL: { current: telemetry.tires.rl + 180 + Math.random() * 40, limit: 450 },
        brakeRR: { current: telemetry.tires.rr + 190 + Math.random() * 40, limit: 450 },
    };

    // Weather
    const weather = (telemetry as any).weather || { condition: 'dry', track_wetness: 0 };

    // Prevent hydration errors by not rendering random values on server
    if (!isMounted) {
        return (
            <div className="h-screen w-screen flex items-center justify-center bg-black">
                <div className="text-synapse-cyan animate-pulse">Loading Neural Cockpit...</div>
            </div>
        );
    }

    return (
        <motion.div
            className="h-screen w-screen flex flex-col overflow-hidden font-kinetic"
            style={{
                background: '#000000',
                fontFamily: "'Rajdhani', sans-serif",
            }}
            animate={criticalAlert ? {
                x: [0, -3, 3, -2, 2, 0],
                transition: { duration: 0.3 }
            } : {}}
        >
            {/* Critical Alert Border Flash */}
            <AnimatePresence>
                {criticalAlert && (
                    <motion.div
                        className="absolute inset-0 pointer-events-none z-50"
                        style={{
                            border: '3px solid #ff0055',
                            boxShadow: 'inset 0 0 50px rgba(255,0,85,0.3)',
                        }}
                        initial={{ opacity: 0 }}
                        animate={{ opacity: [0, 1, 0] }}
                        exit={{ opacity: 0 }}
                        transition={{ duration: 0.3 }}
                    />
                )}
            </AnimatePresence>

            {/* Zone A: The Horizon */}
            <HorizonBar
                lap={telemetry.lap}
                totalLaps={50}
                trackTemp={Math.round(32 + Math.random() * 8)}
                airTemp={28}
                weather={weather.condition as 'dry' | 'damp' | 'wet' | 'monsoon'}
                flagStatus="green"
                sessionTime={telemetry.lap * 95}
            />

            {/* Main Content: Zones B, C, D */}
            <div className="flex-1 grid grid-cols-12 gap-1.5 p-1.5 min-h-0">
                {/* Zone C: Physics Wing (Left) - Expands in corner mode */}
                <motion.div
                    className="rounded-xl overflow-hidden"
                    style={{
                        background: 'rgba(10,10,15,0.7)',
                        border: contextMode === 'corner'
                            ? '1px solid rgba(255,0,85,0.2)'
                            : '1px solid rgba(255,255,255,0.05)',
                        backdropFilter: 'blur(20px)',
                    }}
                    animate={{
                        gridColumn: contextMode === 'corner' ? 'span 4' : 'span 3',
                    }}
                    transition={{ duration: 0.4 }}
                >
                    <PhysicsWing
                        tires={tireData}
                        compound={((telemetry.ai_perception as any)?.tire_model?.compound || 'SOFT') as 'SOFT' | 'MEDIUM' | 'HARD' | 'INTERMEDIATE' | 'WET'}
                        ersPercent={telemetry.ers}
                        ersMode={ersMode}
                        fuelPercent={Math.max(10, 55 - telemetry.lap * 0.9)}
                        brakeBias={55 + Math.random() * 3}
                        aeroBalance={48 + Math.random() * 4}
                        aeroMode={telemetry.drs ? 'z-mode' : 'balanced'}
                        drs={telemetry.drs}
                        mgukDeploy={mgukEnergy}
                        mgukClipping={mgukEnergy >= 3.8}
                        rideHeights={rideHeightHistory}
                        temps={temps}
                        contextMode={contextMode}
                    />
                </motion.div>

                {/* Zone B: Neural Core (Center) */}
                <motion.div
                    animate={{
                        gridColumn: contextMode === 'corner' ? 'span 5' : 'span 6',
                    }}
                    transition={{ duration: 0.4 }}
                >
                    <NeuralCore
                        speed={telemetry.speed}
                        throttle={telemetry.throttle}
                        brake={telemetry.brake}
                        steering={0}
                        drs={telemetry.drs}
                        gForce={gForce}
                        tireTemps={telemetry.tires}
                        brakeZone={telemetry.brake > 0.5}
                    />
                </motion.div>

                {/* Zone D: Strategist Wing (Right) - Expands in straight mode */}
                <motion.div
                    className="rounded-xl overflow-hidden"
                    style={{
                        background: 'rgba(10,10,15,0.7)',
                        border: contextMode === 'straight'
                            ? '1px solid rgba(0,240,255,0.2)'
                            : '1px solid rgba(255,255,255,0.05)',
                        backdropFilter: 'blur(20px)',
                    }}
                    animate={{
                        gridColumn: contextMode === 'corner' ? 'span 3' : 'span 3',
                    }}
                    transition={{ duration: 0.4 }}
                >
                    <StrategistWing
                        currentLap={telemetry.lap}
                        totalLaps={50}
                        currentStrategy={{
                            stops: strategy.stops || 1,
                            pitLap: strategy.pit_lap || 22,
                            startCompound: strategy.start_compound || 'SOFT',
                            nextCompound: strategy.next_compound || 'MEDIUM',
                        }}
                        alternativeStrategies={[
                            { name: 'Plan B', stops: 2, pitLap: 15, deltaTime: 2.5 },
                            { name: 'Plan C', stops: 1, pitLap: 28, deltaTime: 5.8 },
                        ]}
                        rivalAhead={{
                            position: Math.max(1, telemetry.position - 1),
                            name: 'VER',
                            gap: 1.2 + Math.random() * 2,
                            catchRate: 0.15 + Math.random() * 0.3,
                        }}
                        rivalBehind={{
                            position: telemetry.position + 1,
                            name: 'HAM',
                            gap: 2.5 + Math.random() * 1.5,
                            catchRate: -0.05 + Math.random() * 0.15,
                        }}
                        overtakeProbability={((telemetry.ai_perception as any)?.overtake_probability || 0.4) * 100}
                        pitExitPosition={telemetry.position + 2}
                        pitExitBehind="NOR"
                        lastLapTime={88.5 + Math.random() * 2}
                        theoreticalBest={87.234}
                        rivalLapTime={88.1}
                        contextMode={contextMode}
                        fuelPercent={Math.max(10, 55 - telemetry.lap * 0.9)}
                        aeroBalance={48 + Math.random() * 4}
                        mgukDeploy={mgukEnergy}
                        mgukClipping={mgukEnergy >= 3.8}
                    />
                </motion.div>
            </div>

            {/* Zone E: Component Health Bar (Compact) */}
            <div className="px-1.5 pb-1.5">
                <CompactHealthBar updateInterval={500} />
            </div>

            {/* Zone F: Command Deck (Bottom) */}
            <div className="h-28 px-1.5 pb-1.5">
                <CommandDeck telemetry={telemetry} />
            </div>

            {/* Connection Status */}
            <motion.div
                className="fixed top-16 right-3 flex items-center gap-1.5 px-2.5 py-1 rounded-lg z-50"
                style={{
                    background: 'rgba(10,10,15,0.9)',
                    border: `1px solid ${isConnected ? 'rgba(0,255,157,0.3)' : 'rgba(255,0,85,0.3)'}`,
                }}
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 1 }}
            >
                <motion.div
                    className={`w-1.5 h-1.5 rounded-full ${isConnected ? 'bg-thermal-green' : 'bg-crimson-laser'}`}
                    animate={{ opacity: isConnected ? 1 : [1, 0.3, 1] }}
                    transition={{ duration: 1, repeat: isConnected ? 0 : Infinity }}
                />
                <span className="text-[9px] text-titanium-grey tracking-wider">
                    {isConnected ? 'LIVE' : 'OFFLINE'}
                </span>
            </motion.div>

            {/* Context Mode Indicator */}
            <motion.div
                className="fixed bottom-32 left-1/2 -translate-x-1/2 flex items-center gap-2 px-3 py-1.5 rounded-full z-40"
                style={{
                    background: 'rgba(10,10,15,0.8)',
                    border: `1px solid ${contextMode === 'corner' ? 'rgba(255,0,85,0.3)' : 'rgba(0,240,255,0.3)'}`,
                }}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 0.7, y: 0 }}
                whileHover={{ opacity: 1 }}
            >
                <motion.div
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: contextMode === 'corner' ? '#ff0055' : '#00f0ff' }}
                    animate={{ scale: [1, 1.2, 1] }}
                    transition={{ duration: 0.8, repeat: Infinity }}
                />
                <span className="text-[10px] tracking-widest" style={{ color: contextMode === 'corner' ? '#ff0055' : '#00f0ff' }}>
                    {contextMode === 'corner' ? 'CORNERING' : 'STRAIGHT'}
                </span>
            </motion.div>
        </motion.div>
    );
}
