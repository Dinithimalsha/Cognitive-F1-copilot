"use client";

import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/**
 * DeltaBar - Shows lap time delta with color-coded indication
 * 
 * Features:
 * - Green = Faster than reference
 * - Red = Slower than reference
 * - Animated transitions
 * - ±X.XXX format
 */

interface DeltaBarProps {
    /** Delta time in seconds (negative = faster, positive = slower) */
    delta: number;
    /** Label to display */
    label?: string;
    /** Size variant */
    size?: 'sm' | 'md' | 'lg';
    /** Show plus/minus sign */
    showSign?: boolean;
    /** Decimal places */
    decimals?: number;
    /** Enable animated bar visualization */
    showBar?: boolean;
    /** Maximum delta for bar scale (in seconds) */
    maxDelta?: number;
}

const sizeClasses = {
    sm: { text: 'text-sm', label: 'text-[8px]' },
    md: { text: 'text-lg', label: 'text-[10px]' },
    lg: { text: 'text-2xl', label: 'text-xs' },
};

export const DeltaBar: React.FC<DeltaBarProps> = React.memo(({
    delta,
    label = 'DELTA',
    size = 'md',
    showSign = true,
    decimals = 3,
    showBar = true,
    maxDelta = 5,
}) => {
    const isFaster = delta < 0;
    const isNeutral = Math.abs(delta) < 0.001;

    const color = isNeutral ? '#888' : isFaster ? '#22c55e' : '#ef4444';
    const bgColor = isNeutral ? 'rgba(136,136,136,0.1)' : isFaster ? 'rgba(34,197,94,0.15)' : 'rgba(239,68,68,0.15)';

    const sign = showSign ? (isFaster ? '-' : '+') : '';
    const displayValue = Math.abs(delta).toFixed(decimals);

    // Calculate bar width (clamped to maxDelta)
    const barPercent = Math.min(100, (Math.abs(delta) / maxDelta) * 100);

    const { text: textClass, label: labelClass } = sizeClasses[size];

    return (
        <div className="flex flex-col gap-1">
            {/* Label */}
            <div className="flex items-center justify-between">
                <span className={`${labelClass} font-medium tracking-[0.15em] text-gray-500 uppercase`}>
                    {label}
                </span>

                {/* Value */}
                <motion.span
                    className={`${textClass} font-mono font-bold tabular-nums`}
                    style={{ color, textShadow: `0 0 10px ${color}40` }}
                    key={delta.toFixed(3)}
                    initial={{ opacity: 0, scale: 0.8 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ duration: 0.2 }}
                >
                    {isNeutral ? '±0.000' : `${sign}${displayValue}`}
                </motion.span>
            </div>

            {/* Bar Visualization */}
            {showBar && (
                <div className="relative h-2 w-full bg-black/30 rounded-full overflow-hidden">
                    {/* Center line */}
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-gray-600" />

                    {/* Delta bar - grows from center */}
                    <AnimatePresence mode="wait">
                        <motion.div
                            className="absolute top-0 h-full rounded-full"
                            style={{
                                backgroundColor: color,
                                boxShadow: `0 0 8px ${color}60`,
                                left: isFaster ? `${50 - barPercent / 2}%` : '50%',
                                width: `${barPercent / 2}%`,
                            }}
                            initial={{ width: 0 }}
                            animate={{ width: `${barPercent / 2}%` }}
                            transition={{ duration: 0.3, ease: "easeOut" }}
                        />
                    </AnimatePresence>
                </div>
            )}
        </div>
    );
});

DeltaBar.displayName = 'DeltaBar';

export default DeltaBar;
