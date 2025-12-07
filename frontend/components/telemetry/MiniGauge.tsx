"use client";

import React from 'react';
import { motion } from 'framer-motion';

/**
 * MiniGauge - Production-grade circular gauge component
 * 
 * Features:
 * - Animated SVG ring with gradient
 * - Configurable size, colors, and stroke width
 * - Glow effect for futuristic look
 * - Memoized for performance
 */

interface MiniGaugeProps {
    /** Current value (0-100) */
    value: number;
    /** Maximum value for percentage calculation */
    max?: number;
    /** Display label */
    label?: string;
    /** Primary color (hex or CSS color) */
    color?: string;
    /** Secondary color for gradient (optional) */
    gradientEnd?: string;
    /** Gauge diameter in pixels */
    size?: number;
    /** Ring stroke width */
    strokeWidth?: number;
    /** Show percentage instead of raw value */
    showPercent?: boolean;
    /** Custom value suffix */
    suffix?: string;
    /** Enable glow effect */
    glow?: boolean;
    /** Icon to display in center (React node) */
    icon?: React.ReactNode;
    /** Font size for value display */
    fontSize?: 'xs' | 'sm' | 'md' | 'lg' | 'xl';
}

const fontSizes = {
    xs: 'text-xs',
    sm: 'text-sm',
    md: 'text-base',
    lg: 'text-lg',
    xl: 'text-xl',
};

export const MiniGauge: React.FC<MiniGaugeProps> = React.memo(({
    value,
    max = 100,
    label,
    color = '#00f0ff',
    gradientEnd,
    size = 60,
    strokeWidth = 4,
    showPercent = false,
    suffix = '',
    glow = true,
    icon,
    fontSize = 'md',
}) => {
    // Calculate dimensions
    const radius = (size - strokeWidth) / 2;
    const circumference = 2 * Math.PI * radius;
    const percentage = Math.min(100, Math.max(0, (value / max) * 100));
    const offset = circumference - (percentage / 100) * circumference;

    // Generate unique gradient ID
    const gradientId = `gauge-gradient-${Math.random().toString(36).substr(2, 9)}`;
    const displayValue = showPercent ? `${Math.round(percentage)}` : Math.round(value);

    return (
        <div className="flex flex-col items-center gap-1">
            <div className="relative" style={{ width: size, height: size }}>
                <svg
                    className="transform -rotate-90"
                    width={size}
                    height={size}
                    style={{ filter: glow ? `drop-shadow(0 0 6px ${color}60)` : 'none' }}
                >
                    {/* Gradient Definition */}
                    <defs>
                        <linearGradient id={gradientId} x1="0%" y1="0%" x2="100%" y2="0%">
                            <stop offset="0%" stopColor={color} stopOpacity="0.3" />
                            <stop offset="100%" stopColor={gradientEnd || color} />
                        </linearGradient>
                    </defs>

                    {/* Background Ring */}
                    <circle
                        cx={size / 2}
                        cy={size / 2}
                        r={radius}
                        fill="none"
                        stroke="rgba(255,255,255,0.08)"
                        strokeWidth={strokeWidth}
                    />

                    {/* Progress Ring */}
                    <motion.circle
                        cx={size / 2}
                        cy={size / 2}
                        r={radius}
                        fill="none"
                        stroke={`url(#${gradientId})`}
                        strokeWidth={strokeWidth}
                        strokeLinecap="round"
                        strokeDasharray={circumference}
                        initial={{ strokeDashoffset: circumference }}
                        animate={{ strokeDashoffset: offset }}
                        transition={{ duration: 0.8, ease: "easeOut" }}
                    />
                </svg>

                {/* Center Content */}
                <div className="absolute inset-0 flex items-center justify-center">
                    {icon ? (
                        <div style={{ color }}>{icon}</div>
                    ) : (
                        <span
                            className={`font-bold tabular-nums ${fontSizes[fontSize]}`}
                            style={{ color, textShadow: glow ? `0 0 10px ${color}50` : 'none' }}
                        >
                            {displayValue}{showPercent ? '%' : suffix}
                        </span>
                    )}
                </div>
            </div>

            {/* Label */}
            {label && (
                <span className="text-[9px] font-medium tracking-[0.15em] text-gray-500 uppercase">
                    {label}
                </span>
            )}
        </div>
    );
});

MiniGauge.displayName = 'MiniGauge';

export default MiniGauge;
