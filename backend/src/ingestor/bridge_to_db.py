"""
TimescaleDB Bridge for Historical F1 Data Ingestion

Orchestrates the ingestion of entire F1 seasons into the training_telemetry
hypertable for RL agent training.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, List
import fastf1
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from ingestor.f1_data_2026 import get_race_telemetry_for_training, get_session_metadata


class F1DataIngestor:
    """Manages historical F1 data ingestion into TimescaleDB."""
    
    def __init__(self, db_uri: str, cache_dir: str = '.fastf1-cache'):
        """
        Initialize the data ingestion pipeline.
        
        Args:
            db_uri: PostgreSQL/TimescaleDB connection string
            cache_dir: Directory for FastF1 cache storage
        """
        self.db_engine = create_engine(db_uri)
        self.cache_dir = cache_dir
        
        # Enable FastF1 caching to avoid re-downloading data
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        fastf1.Cache.enable_cache(cache_dir)
    
    def test_connection(self) -> bool:
        """Test database connectivity."""
        try:
            with self.db_engine.connect() as conn:
                result = conn.execute(text("SELECT 1"))
                print("✓ Database connection successful")
                return True
        except Exception as e:
            print(f"✗ Database connection failed: {e}")
            return False
    
    def ingest_session(
        self,
        year: int,
        round_num: int,
        session_type: str = 'R'
    ) -> int:
        """
        Ingest a single F1 session into the database.
        
        Args:
            year: Season year
            round_num: Round number in the season
            session_type: 'R' = Race, 'Q' = Qualifying, 'FP1/2/3' = Practice
        
        Returns:
            Number of rows inserted
        """
        try:
            print(f"\n--- Processing {year} Round {round_num} ({session_type}) ---")
            
            # Load session from FastF1 API
            session = fastf1.get_session(year, round_num, session_type)
            metadata = get_session_metadata(session)
            
            print(f"Location: {metadata['location']}")
            print(f"Date: {metadata['session_date']}")
            print("Fetching telemetry data...")
            
            # Extract and normalize data
            training_data = get_race_telemetry_for_training(session)
            
            if training_data.empty:
                print("⚠ No data extracted (session may be incomplete)")
                return 0
            
            # Add session metadata
            session_id = f"{year}_R{round_num}_{session_type}"
            training_data['session_id'] = session_id
            
            # Bulk insert to TimescaleDB
            row_count = len(training_data)
            print(f"Inserting {row_count:,} rows into training_telemetry...")
            
            training_data.to_sql(
                'training_telemetry',
                self.db_engine,
                if_exists='append',
                index=False,
                method='multi',
                chunksize=10000
            )
            
            print(f"✓ Successfully ingested {row_count:,} rows")
            return row_count
            
        except Exception as e:
            print(f"✗ Failed to ingest Round {round_num}: {e}")
            return 0
    
    def ingest_season(
        self,
        year: int,
        rounds: Optional[List[int]] = None,
        session_types: List[str] = ['R']
    ) -> dict:
        """
        Ingest an entire F1 season (or specified rounds).
        
        Args:
            year: Season year
            rounds: List of round numbers to ingest (None = all rounds)
            session_types: Session types to ingest (default: Race only)
        
        Returns:
            Dictionary with ingestion statistics
        """
        print(f"\n{'='*60}")
        print(f"Starting F1 {year} Season Ingestion")
        print(f"{'='*60}")
        
        # Get season schedule
        schedule = fastf1.get_event_schedule(year)
        
        if rounds is None:
            rounds = schedule['RoundNumber'].tolist()
        
        stats = {
            'total_rounds': len(rounds),
            'successful': 0,
            'failed': 0,
            'total_rows': 0
        }
        
        for round_num in rounds:
            for session_type in session_types:
                rows_inserted = self.ingest_session(year, round_num, session_type)
                
                if rows_inserted > 0:
                    stats['successful'] += 1
                    stats['total_rows'] += rows_inserted
                else:
                    stats['failed'] += 1
        
        print(f"\n{'='*60}")
        print(f"Ingestion Complete")
        print(f"{'='*60}")
        print(f"Successful: {stats['successful']}/{stats['total_rounds']}")
        print(f"Failed: {stats['failed']}/{stats['total_rounds']}")
        print(f"Total rows inserted: {stats['total_rows']:,}")
        
        return stats


def main():
    """CLI entry point for data ingestion."""
    parser = argparse.ArgumentParser(
        description='Ingest historical F1 telemetry data into TimescaleDB'
    )
    parser.add_argument(
        '--year',
        type=int,
        required=True,
        help='F1 season year to ingest'
    )
    parser.add_argument(
        '--rounds',
        type=str,
        default=None,
        help='Comma-separated round numbers (e.g., "1,2,3" or "1-5"), default: all'
    )
    parser.add_argument(
        '--session-types',
        type=str,
        default='R',
        help='Comma-separated session types (R,Q,FP1,FP2,FP3), default: R'
    )
    parser.add_argument(
        '--db-uri',
        type=str,
        default=None,
        help='TimescaleDB connection URI (or use TIMESCALE_DB_URI env var)'
    )
    parser.add_argument(
        '--test-connection',
        action='store_true',
        help='Test database connection and exit'
    )
    
    args = parser.parse_args()
    
    # Get database URI
    db_uri = args.db_uri or os.getenv('TIMESCALE_DB_URI')
    if not db_uri:
        print("Error: Database URI not provided. Use --db-uri or set TIMESCALE_DB_URI env var")
        sys.exit(1)
    
    # Initialize ingestor
    ingestor = F1DataIngestor(db_uri)
    
    # Test connection if requested
    if args.test_connection:
        if ingestor.test_connection():
            print("Connection test successful!")
            sys.exit(0)
        else:
            sys.exit(1)
    
    # Parse rounds
    rounds = None
    if args.rounds:
        if '-' in args.rounds:
            start, end = map(int, args.rounds.split('-'))
            rounds = list(range(start, end + 1))
        else:
            rounds = [int(r.strip()) for r in args.rounds.split(',')]
    
    # Parse session types
    session_types = [s.strip().upper() for s in args.session_types.split(',')]
    
    # Run ingestion
    ingestor.ingest_season(args.year, rounds, session_types)


if __name__ == '__main__':
    main()
