"use client";

import { motion } from 'framer-motion';
import TelemetryGrid from '@/components/telemetry/TelemetryGrid';
import HolographicTire from '@/components/telemetry/HolographicTire';
import CarModel3D from '@/components/digital-twin/CarModel3D';

import LidarOverlay from '@/components/neural/LidarOverlay';
import RewardGraph from '@/components/neural/RewardGraph';
import GhostCarOverlay from '@/components/neural/GhostCarOverlay';
import OvertakeGauge from '@/components/neural/OvertakeGauge';

interface FocusStageProps {
    telemetry: {
        lap: number;
        position: number;
        gap_to_rival?: number;
        speed: number;
        rpm: number;
        gear: number;
        throttle: number;
        brake: number;
        drs: boolean;
        ers: number;
        tires: {
            fl: number;
            fr: number;
            rl: number;
            rr: number;
        };
        ai_perception?: {
            lookahead_rays: Array<{
                distance: number;
                curvature: number;
                color: string;
            }>;
            current_reward: number;
            model_stage: number | null;
            track_curvature: number;
            optimal_line?: Array<{
                s: number;
                x: number;
                y: number;
                velocity: number;
                braking_zone: boolean;
            }>;
            overtake_probability?: number;
            overtake_zones?: Array<{
                zone: string;
            }>;
        };
    };
}

export default function FocusStage({ telemetry }: FocusStageProps) {
    return (
        <div className="flex-1 w-full p-4 grid grid-cols-12 gap-4 overflow-hidden h-full">
            {/* Left: Telemetry */}
            <motion.div
                initial={{ x: -100, opacity: 0 }}
                animate={{ x: 0, opacity: 1 }}
                transition={{ duration: 0.8, delay: 0.2 }}
                className="col-span-3 flex flex-col justify-center"
            >
                <TelemetryGrid telemetry={telemetry} />
            </motion.div>

            {/* Center: 3D Car Visualization */}
            <motion.div
                initial={{ scale: 0.8, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                transition={{ duration: 1, delay: 0.4 }}
                className="col-span-6 flex items-center justify-center relative"
            >
                <div className="glass-panel w-full h-full relative overflow-hidden">
                    <CarModel3D />
                    <LidarOverlay rays={telemetry.ai_perception?.lookahead_rays} />
                    <GhostCarOverlay
                        optimalLine={telemetry.ai_perception?.optimal_line}
                        rivalGap={telemetry.gap_to_rival}
                    />

                    {/* Neural Reward Signal */}
                    <div className="absolute bottom-4 left-4 right-4 h-24 opacity-80 pointer-events-none">
                        <RewardGraph currentReward={telemetry.ai_perception?.current_reward || 0} />
                    </div>

                    {/* Overtake Intelligence HUD */}
                    <div className="absolute top-4 right-4 transform scale-75 origin-top-right pointer-events-none">
                        <OvertakeGauge
                            probability={telemetry.ai_perception?.overtake_probability || 0}
                            zone={telemetry.ai_perception?.overtake_zones?.[0]?.zone || 'straight'}
                        />
                    </div>
                </div>
            </motion.div>

            {/* Right: Holographic Tires */}
            <motion.div
                initial={{ x: 100, opacity: 0 }}
                animate={{ x: 0, opacity: 1 }}
                transition={{ duration: 0.8, delay: 0.2 }}
                className="col-span-3 flex flex-col justify-center gap-4"
            >
                <div className="grid grid-cols-2 gap-2">
                    <HolographicTire position="FL" temperature={telemetry.tires.fl} />
                    <HolographicTire position="FR" temperature={telemetry.tires.fr} />
                </div>
                <div className="grid grid-cols-2 gap-2">
                    <HolographicTire position="RL" temperature={telemetry.tires.rl} />
                    <HolographicTire position="RR" temperature={telemetry.tires.rr} />
                </div>
            </motion.div>
        </div>
    );
}
