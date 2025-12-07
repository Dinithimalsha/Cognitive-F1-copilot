import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

interface AIStatus {
    mode: string;
    current_stage: number | null;
    available_models: number[];
}

const ModelSelector = () => {
    const [status, setStatus] = useState<AIStatus | null>(null);
    const [isOpen, setIsOpen] = useState(false);
    const [isLoading, setIsLoading] = useState(false);

    const fetchStatus = async () => {
        try {
            const res = await fetch('http://localhost:8000/ai/status');
            const data = await res.json();
            setStatus(data);
        } catch (e) {
            console.error('Failed to fetch AI status:', e);
        }
    };

    useEffect(() => {
        fetchStatus();
        const interval = setInterval(fetchStatus, 5000); // Poll every 5s
        return () => clearInterval(interval);
    }, []);

    const handleLoadModel = async (stage: number | null) => {
        setIsLoading(true);
        try {
            const payload = stage === null ? { mode: 'manual' } : { stage };
            await fetch('http://localhost:8000/ai/load-model', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            await fetchStatus(); // Refresh status immediately
            setIsOpen(false);
        } catch (e) {
            console.error('Failed to load model:', e);
        } finally {
            setIsLoading(false);
        }
    };

    if (!status) return null;

    const currentLabel = status.mode === 'manual'
        ? 'MANUAL CONTROL'
        : `NEURAL STAGE ${status.current_stage}`;

    return (
        <div className="relative z-50">
            {/* Trigger Button */}
            <button
                onClick={() => setIsOpen(!isOpen)}
                className={`
                    flex items-center space-x-3 px-4 py-2 rounded-lg border backdrop-blur-md transition-all
                    ${status.mode === 'manual'
                        ? 'bg-black/40 border-titanium-grey/30 text-titanium-grey hover:border-titanium-grey'
                        : 'bg-synapse-cyan/10 border-synapse-cyan/50 text-synapse-cyan shadow-[0_0_15px_rgba(0,255,255,0.3)]'
                    }
                `}
            >
                <div className={`w-2 h-2 rounded-full ${status.mode === 'manual' ? 'bg-titanium-grey' : 'bg-synapse-cyan animate-pulse'}`} />
                <span className="font-rajdhani font-bold tracking-wider text-sm">
                    {isLoading ? 'UPLOADING...' : currentLabel}
                </span>
                <svg className={`w-4 h-4 transition-transform ${isOpen ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                </svg>
            </button>

            {/* Dropdown Menu */}
            <AnimatePresence>
                {isOpen && (
                    <motion.div
                        initial={{ opacity: 0, y: -10 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -10 }}
                        className="absolute top-full right-0 mt-2 w-64 bg-black/90 border border-white/10 rounded-lg shadow-2xl backdrop-blur-xl overflow-hidden"
                    >
                        <div className="p-2 space-y-1">
                            {/* Manual Option */}
                            <button
                                onClick={() => handleLoadModel(null)}
                                className={`w-full text-left px-3 py-2 rounded text-sm font-rajdhani tracking-wide transition-colors
                                    ${status.mode === 'manual'
                                        ? 'bg-white/10 text-white'
                                        : 'text-titanium-grey hover:bg-white/5 hover:text-white'
                                    }
                                `}
                            >
                                MANUAL OVERRIDE
                            </button>

                            <div className="h-px bg-white/10 my-1" />

                            {/* Available Models */}
                            {status.available_models.map((stage) => (
                                <button
                                    key={stage}
                                    onClick={() => handleLoadModel(stage)}
                                    className={`w-full text-left px-3 py-2 rounded text-sm font-rajdhani tracking-wide transition-colors flex justify-between items-center
                                        ${status.current_stage === stage
                                            ? 'bg-synapse-cyan/20 text-synapse-cyan'
                                            : 'text-titanium-grey hover:bg-synapse-cyan/10 hover:text-synapse-cyan'
                                        }
                                    `}
                                >
                                    <span>NEURAL STAGE {stage}</span>
                                    {status.current_stage === stage && (
                                        <span className="text-[10px] bg-synapse-cyan/20 px-1 rounded">ACTIVE</span>
                                    )}
                                </button>
                            ))}
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    );
};

export default ModelSelector;
