"""
Multi-Agent Race Coordination Service - F1 Team Strategy

Team-wide strategic coordination with conflict resolution and team orders.

Research Foundation:
- F1 team radio communication with pit wall + factory support
- Billions of strategy simulations per race weekend (Plan A/B/C)
- Team orders for championship optimization (McLaren Hungary/Brazil 2024)
- Conflict resolution through strategic prioritization
- Pit stop synchronization with 2-3 lap stagger to avoid congestion

Senior Engineer Notes:
- Multi-agent coordination requires priority-based conflict resolution
- Championship standings drive team order decisions
- Pit synchronization critical to avoid pit lane congestion
- Integration with traffic prediction, risk assessment, telemetry
- Performance target: <100ms for coordination decisions
"""

import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import time
import uuid

class ConflictType(Enum):
    """Types of strategic conflicts between agents."""
    POSITION = "POSITION"
    PIT_WINDOW = "PIT_WINDOW"
    TIRE_CHOICE = "TIRE_CHOICE"
    RESOURCE = "RESOURCE"

class OrderAction(Enum):
    """Team order actions."""
    SWAP_POSITION = "SWAP_POSITION"
    HOLD_POSITION = "HOLD_POSITION"
    LET_PASS = "LET_PASS"
    MAINTAIN_GAP = "MAINTAIN_GAP"

@dataclass
class AgentState:
    """Individual agent (car) state."""
    agent_id: str
    position: int
    tire_compound: str
    tire_age_laps: int
    fuel_remaining: float
    last_lap_time: float
    health_scores: Dict[str, float]
    current_strategy: str  # 'PLAN_A', 'PLAN_B', 'PLAN_C'
    championship_points: int = 0

@dataclass
class TeamOrder:
    """Team order instruction."""
    order_id: str
    from_agent: str
    to_agent: str
    action: str
    reason: str
    priority: str  # 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
    timestamp: float
    executed: bool = False

@dataclass
class StrategyConflict:
    """Detected conflict between agents."""
    conflict_id: str
    agents_involved: List[str]
    conflict_type: str
    severity: str  # 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
    resolution: Optional[str] = None

@dataclass
class CoordinatedDecision:
    """Team-wide coordinated decision."""
    decision_id: str
    decision_type: str
    affected_agents: List[str]
    actions: Dict[str, str]  # agent_id -> action
    rationale: str
    timestamp: float

class MultiAgentCoordinationService:
    """
    F1 multi-agent race coordination with conflict resolution.
    
    Implements research-backed algorithms for:
    - Multi-car strategy coordination
    - Conflict detection and resolution
    - Team orders management
    - Pit stop synchronization
    
    Performance: <100ms for coordination decisions
    
    Example:
        >>> service = MultiAgentCoordinationService()
        >>> agents = [AgentState('car_1', 1, ...), AgentState('car_2', 3, ...)]
        >>> decision = service.coordinate_strategy(agents, {'current_lap': 20})
    """
    
    # Team order priority weights (from F1 research)
    ORDER_PRIORITY_WEIGHTS = {
        'CHAMPIONSHIP_CRITICAL': 1.0,    # Must execute for championship
        'TEAM_POINTS': 0.8,               # Optimize team points
        'AVOID_COLLISION': 0.9,           # Prevent teammate contact
        'RESOURCE_MANAGEMENT': 0.6        # Fuel, tire conservation
    }
    
    # Conflict severity thresholds
    CONFLICT_SEVERITY_HIGH = 0.7
    CONFLICT_SEVERITY_MEDIUM = 0.4
    
    # Pit stop stagger (laps)
    MIN_PIT_STAGGER = 2  # Minimum laps between teammate pit stops
    
    def __init__(self):
        self.team_orders_history: List[TeamOrder] = []
        self.conflicts_resolved: List[StrategyConflict] = []
        self.coordination_history: List[CoordinatedDecision] = []
        self.decision_counter = 0
    
    def coordinate_strategy(
        self,
        agents: List[AgentState],
        race_context: Dict[str, Any]
    ) -> CoordinatedDecision:
        """
        Coordinate team-wide strategy across all agents.
        
        Algorithm:
        1. Analyze current agent states
        2. Generate proposed actions for each agent
        3. Detect potential conflicts
        4. Resolve conflicts with priority rules
        5. Generate coordinated decision
        
        Args:
            agents: List of agent states
            race_context: Current race conditions (lap, weather, safety_car, etc.)
            
        Returns:
            CoordinatedDecision with actions for each agent
            
        Example:
            >>> decision = service.coordinate_strategy(agents, {'current_lap': 20})
            >>> assert len(decision.affected_agents) == len(agents)
        """
        if not agents:
            raise ValueError("At least one agent required for coordination")
        
        # 1. Generate proposed actions
        proposed_actions = self._generate_proposed_actions(agents, race_context)
        
        # 2. Detect conflicts
        conflicts = self.detect_conflicts(agents, proposed_actions)
        
        # 3. Resolve conflicts
        resolved_actions = proposed_actions.copy()
        for conflict in conflicts:
            resolution = self.resolve_conflict(conflict, agents)
            conflict.resolution = resolution
            self.conflicts_resolved.append(conflict)
            
            # Apply resolution to actions
            resolved_actions = self._apply_resolution(resolved_actions, conflict, resolution, agents)
        
        # 4. Generate coordinated decision
        self.decision_counter += 1
        decision = CoordinatedDecision(
            decision_id=f"COORD_{self.decision_counter:04d}",
            decision_type="TEAM_STRATEGY",
            affected_agents=[a.agent_id for a in agents],
            actions=resolved_actions,
            rationale=self._generate_rationale(agents, conflicts, resolved_actions),
            timestamp=time.time()
        )
        
        self.coordination_history.append(decision)
        return decision
    
    def detect_conflicts(
        self,
        agents: List[AgentState],
        proposed_actions: Dict[str, str]
    ) -> List[StrategyConflict]:
        """
        Detect strategic conflicts between agents.
        
        Conflict types:
        - POSITION: Both agents want same track position
        - PIT_WINDOW: Overlapping pit windows (pit lane congestion)
        - TIRE_CHOICE: Conflicting tire strategies
        - RESOURCE: Insufficient team resources
        
        Args:
            agents: Current agent states
            proposed_actions: Proposed actions per agent
            
        Returns:
            List of detected conflicts
            
        Example:
            >>> conflicts = service.detect_conflicts(agents, {'car_1': 'PIT_LAP_20', 'car_2': 'PIT_LAP_20'})
            >>> assert any(c.conflict_type == 'PIT_WINDOW' for c in conflicts)
        """
        conflicts = []
        
        # Check for pit window conflicts (same lap)
        pit_actions = {aid: action for aid, action in proposed_actions.items() 
                      if 'PIT_LAP' in action}
        
        if len(pit_actions) >= 2:
            pit_laps = {}
            for agent_id, action in pit_actions.items():
                lap = int(action.split('_')[-1])
                if lap not in pit_laps:
                    pit_laps[lap] = []
                pit_laps[lap].append(agent_id)
            
            # Detect overlaps (same lap or within MIN_PIT_STAGGER)
            for lap, agent_ids in pit_laps.items():
                if len(agent_ids) > 1:
                    conflicts.append(StrategyConflict(
                        conflict_id=str(uuid.uuid4())[:8],
                        agents_involved=agent_ids,
                        conflict_type='PIT_WINDOW',
                        severity='HIGH'
                    ))
                
                # Check for near-overlaps
                for other_lap, other_agents in pit_laps.items():
                    if other_lap != lap and abs(other_lap - lap) < self.MIN_PIT_STAGGER:
                        if len(other_agents) > 0:
                            conflicts.append(StrategyConflict(
                                conflict_id=str(uuid.uuid4())[:8],
                                agents_involved=agent_ids + other_agents,
                                conflict_type='PIT_WINDOW',
                                severity='MEDIUM'
                            ))
        
        # Check for position conflicts (agents trying to occupy same position)
        position_targets = {}
        for agent_id, action in proposed_actions.items():
            if 'POSITION' in action:
                pos = int(action.split('_')[-1])
                if pos not in position_targets:
                    position_targets[pos] = []
                position_targets[pos].append(agent_id)
        
        for pos, agent_ids in position_targets.items():
            if len(agent_ids) > 1:
                conflicts.append(StrategyConflict(
                    conflict_id=str(uuid.uuid4())[:8],
                    agents_involved=agent_ids,
                    conflict_type='POSITION',
                    severity='HIGH'
                ))
        
        return conflicts
    
    def resolve_conflict(
        self,
        conflict: StrategyConflict,
        agents: List[AgentState]
    ) -> str:
        """
        Resolve strategic conflict using priority rules.
        
        Resolution strategies:
        - Championship priority: Support higher-placed driver
        - Stagger windows: Offset pit stops by MIN_PIT_STAGGER laps
        - Differentiate strategy: Different tire compounds
        - Allocate by position: Lead car gets preference
        
        Args:
            conflict: Detected conflict
            agents: Current agent states
            
        Returns:
            Resolution strategy description
            
        Example:
            >>> resolution = service.resolve_conflict(conflict, agents)
            >>> assert 'championship' in resolution.lower() or 'stagger' in resolution.lower()
        """
        agent_map = {a.agent_id: a for a in agents}
        involved_agents = [agent_map[aid] for aid in conflict.agents_involved if aid in agent_map]
        
        if len(involved_agents) < 2:
            return "No resolution needed"
        
        if conflict.conflict_type == 'PIT_WINDOW':
            # Stagger pit stops based on championship standings
            involved_agents.sort(key=lambda a: a.championship_points, reverse=True)
            return f"Stagger pit stops: {involved_agents[0].agent_id} first, others +{self.MIN_PIT_STAGGER} laps"
        
        elif conflict.conflict_type == 'POSITION':
            # Championship priority
            involved_agents.sort(key=lambda a: a.championship_points, reverse=True)
            return f"Championship priority: {involved_agents[0].agent_id} maintains position"
        
        elif conflict.conflict_type == 'TIRE_CHOICE':
            # Differentiate strategies
            return f"Differentiate: {involved_agents[0].agent_id} soft, {involved_agents[1].agent_id} medium"
        
        else:  # RESOURCE
            # Allocate by current position
            involved_agents.sort(key=lambda a: a.position)
            return f"Position priority: {involved_agents[0].agent_id} gets resource"
    
    def issue_team_order(
        self,
        from_agent: str,
        to_agent: str,
        action: str,
        reason: str,
        priority: str = 'MEDIUM'
    ) -> TeamOrder:
        """
        Issue team order instruction.
        
        Args:
            from_agent: Agent issuing order (or 'TEAM')
            to_agent: Agent receiving order
            action: Action to execute (SWAP_POSITION, HOLD_POSITION, etc.)
            reason: Rationale for order
            priority: Order priority
            
        Returns:
            TeamOrder instruction
            
        Example:
            >>> order = service.issue_team_order('TEAM', 'car_2', 'SWAP_POSITION', 'Championship')
            >>> assert order.priority in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
        """
        order = TeamOrder(
            order_id=f"ORDER_{len(self.team_orders_history) + 1:04d}",
            from_agent=from_agent,
            to_agent=to_agent,
            action=action,
            reason=reason,
            priority=priority,
            timestamp=time.time()
        )
        
        self.team_orders_history.append(order)
        return order
    
    def synchronize_pit_stops(
        self,
        agents: List[AgentState],
        optimal_windows: Dict[str, List[int]]
    ) -> Dict[str, int]:
        """
        Synchronize pit stop timing across agents.
        
        Ensures:
        - No pit lane congestion
        - Staggered stops (minimum MIN_PIT_STAGGER lap gap)
        - Optimal window utilization
        
        Args:
            agents: Current agent states
            optimal_windows: Optimal pit laps per agent
            
        Returns:
            Synchronized pit lap per agent
            
        Example:
            >>> windows = {'car_1': [18, 19, 20], 'car_2': [18, 19, 20]}
            >>> synced = service.synchronize_pit_stops(agents, windows)
            >>> assert abs(synced['car_1'] - synced['car_2']) >= 2
        """
        if not agents or not optimal_windows:
            return {}
        
        # Sort agents by championship points (priority)
        sorted_agents = sorted(agents, key=lambda a: a.championship_points, reverse=True)
        
        synchronized = {}
        used_laps = set()
        
        for agent in sorted_agents:
            if agent.agent_id not in optimal_windows:
                continue
            
            windows = optimal_windows[agent.agent_id]
            
            # Find first available lap with MIN_PIT_STAGGER gap from used laps
            for lap in sorted(windows):
                if all(abs(lap - used_lap) >= self.MIN_PIT_STAGGER for used_lap in used_laps):
                    synchronized[agent.agent_id] = lap
                    used_laps.add(lap)
                    break
            
            # If no valid lap found, use first available + stagger
            if agent.agent_id not in synchronized and windows:
                if used_laps:
                    synchronized[agent.agent_id] = max(used_laps) + self.MIN_PIT_STAGGER
                else:
                    synchronized[agent.agent_id] = windows[0]
                used_laps.add(synchronized[agent.agent_id])
        
        return synchronized
    
    def _generate_proposed_actions(
        self,
        agents: List[AgentState],
        race_context: Dict[str, Any]
    ) -> Dict[str, str]:
        """Generate proposed actions for each agent based on race context."""
        actions = {}
        current_lap = race_context.get('current_lap', 0)
        
        for agent in agents:
            # Simple heuristic: propose pit if tires old
            if agent.tire_age_laps > 15:
                actions[agent.agent_id] = f"PIT_LAP_{current_lap + 2}"
            else:
                actions[agent.agent_id] = f"MAINTAIN_POSITION_{agent.position}"
        
        return actions
    
    def _apply_resolution(
        self,
        actions: Dict[str, str],
        conflict: StrategyConflict,
        resolution: str,
        agents: List[AgentState]
    ) -> Dict[str, str]:
        """Apply conflict resolution to proposed actions."""
        updated_actions = actions.copy()
        
        if conflict.conflict_type == 'PIT_WINDOW' and 'Stagger' in resolution:
            # Extract first agent from resolution
            agent_map = {a.agent_id: a for a in agents}
            involved = [agent_map[aid] for aid in conflict.agents_involved if aid in agent_map]
            
            if len(involved) >= 2:
                # Keep first agent's pit lap, stagger others
                for i, agent in enumerate(involved[1:], 1):
                    if agent.agent_id in actions and 'PIT_LAP' in actions[agent.agent_id]:
                        original_lap = int(actions[agent.agent_id].split('_')[-1])
                        updated_actions[agent.agent_id] = f"PIT_LAP_{original_lap + (i * self.MIN_PIT_STAGGER)}"
        
        return updated_actions
    
    def _generate_rationale(
        self,
        agents: List[AgentState],
        conflicts: List[StrategyConflict],
        actions: Dict[str, str]
    ) -> str:
        """Generate rationale for coordinated decision."""
        if not conflicts:
            return f"No conflicts detected. Coordinating {len(agents)} agents with optimal strategies."
        
        return f"Resolved {len(conflicts)} conflicts: {', '.join(c.conflict_type for c in conflicts)}. " \
               f"Applied championship priority and strategic staggering."
