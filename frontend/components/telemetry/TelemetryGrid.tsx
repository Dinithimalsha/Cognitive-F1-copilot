"use client";

import { motion } from 'framer-motion';

interface TelemetryGridProps {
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
        tires: any;
    };
}

export default function TelemetryGrid({ telemetry }: TelemetryGridProps) {
    const dataPoints = [
        { label: 'POSITION', value: `P${telemetry.position}`, color: 'synapse-cyan' },
        { label: 'LAP', value: telemetry.lap, color: 'plasma-white' },
        { label: 'SPEED', value: `${Math.round(telemetry.speed)} km/h`, color: 'quantum-mint' },
        { label: 'RPM', value: Math.round(telemetry.rpm), color: 'solar-amber' },
        { label: 'GEAR', value: telemetry.gear, color: 'synapse-cyan' },
        { label: 'THROTTLE', value: `${Math.round(telemetry.throttle * 100)}%`, color: 'quantum-mint' },
        { label: 'BRAKE', value: `${Math.round(telemetry.brake * 100)}%`, color: 'hyper-red' },
        { label: 'DRS', value: telemetry.drs ? 'OPEN' : 'CLOSED', color: telemetry.drs ? 'quantum-mint' : 'titanium-grey' },
        { label: 'ERS', value: `${Math.round(telemetry.ers)}%`, color: 'synapse-cyan' },
    ];

    return (
        <div className="grid grid-cols-2 gap-2">
            {dataPoints.map((point, idx) => (
                <motion.div
                    key={point.label}
                    initial={{ x: -50, opacity: 0 }}
                    animate={{ x: 0, opacity: 1 }}
                    transition={{ delay: idx * 0.05 }}
                    className="glass-panel p-2 chamfer-sm flex flex-col justify-between h-16"
                >
                    <div className="text-titanium-grey text-[10px] tracking-wider">{point.label}</div>
                    <div className={`text-${point.color} text-xl font-rajdhani font-bold data-mono leading-none`}>
                        {point.value}
                    </div>
                </motion.div>
            ))}
        </div>
    );
}
