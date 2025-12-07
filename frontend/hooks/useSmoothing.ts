import { useEffect, useState, useRef } from 'react';

/**
 * Custom hook for smooth value transitions
 * Prevents jarring number changes by easing between values
 */
export function useSmoothValue(targetValue: number, duration: number = 300): number {
    const [smoothValue, setSmoothValue] = useState(targetValue);
    const animationRef = useRef<number>();
    const startTimeRef = useRef<number>();
    const startValueRef = useRef<number>(targetValue);

    useEffect(() => {
        if (smoothValue === targetValue) return;

        startValueRef.current = smoothValue;
        startTimeRef.current = Date.now();

        const animate = () => {
            const now = Date.now();
            const elapsed = now - (startTimeRef.current || now);
            const progress = Math.min(elapsed / duration, 1);

            // Ease-out cubic for smooth deceleration
            const easeOut = 1 - Math.pow(1 - progress, 3);
            const current = startValueRef.current + (targetValue - startValueRef.current) * easeOut;

            setSmoothValue(current);

            if (progress < 1) {
                animationRef.current = requestAnimationFrame(animate);
            }
        };

        animationRef.current = requestAnimationFrame(animate);

        return () => {
            if (animationRef.current) {
                cancelAnimationFrame(animationRef.current);
            }
        };
    }, [targetValue, duration]);

    return smoothValue;
}

/**
 * Custom hook for value smoothing with moving average
 * Reduces jitter by averaging recent values
 */
export function useSmoothedValue(value: number, windowSize: number = 3): number {
    const valuesRef = useRef<number[]>([value]);
    const [smoothed, setSmoothed] = useState(value);

    useEffect(() => {
        valuesRef.current.push(value);
        if (valuesRef.current.length > windowSize) {
            valuesRef.current.shift();
        }

        const average = valuesRef.current.reduce((sum, val) => sum + val, 0) / valuesRef.current.length;
        setSmoothed(average);
    }, [value, windowSize]);

    return smoothed;
}
