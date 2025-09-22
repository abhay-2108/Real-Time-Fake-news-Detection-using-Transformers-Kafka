# filepath: kafka_pipeline.py
import pandas as pd
import time
import json
import random
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
import logging

# --- Configuration ---
KAFKA_TOPIC = "malayalam-news"
KAFKA_SERVER = "localhost:9092"
DATA_FILES = [
    "Task-1_trainset.csv",
    "Task-1_trainset_generated_synthetic_200.csv",
    "Task-1_devset.csv",
    "Task-1_testset.csv"
]
SEND_INTERVAL_SECONDS = 10

# --- Configure Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data_sources(files: list) -> pd.DataFrame:
    """
    Loads data from multiple CSV files into one combined DataFrame.
    """
    frames = []
    for file_path in files:
        try:
            df = pd.read_csv(file_path)

            if "text" not in df.columns or "label" not in df.columns:
                logger.warning(f"File '{file_path}' missing required columns. Skipped.")
                continue

            # Clean rows
            df.dropna(subset=["text", "label"], inplace=True)
            df = df[df["text"].str.strip() != ""]

            if not df.empty:
                frames.append(df)
                logger.info(f"Loaded {len(df)} rows from '{file_path}'.")
            else:
                logger.warning(f"File '{file_path}' had no valid rows after cleaning.")

        except FileNotFoundError:
            logger.error(f"File not found: {file_path}. Skipping.")
        except Exception as e:
            logger.error(f"Error reading {file_path}: {e}")

    if not frames:
        return pd.DataFrame()

    combined_df = pd.concat(frames, ignore_index=True)
    logger.info(f"Total combined dataset size: {len(combined_df)} rows.")
    return combined_df


def create_producer():
    """
    Creates and returns a Kafka producer.
    """
    try:
        producer = KafkaProducer(
            bootstrap_servers=[KAFKA_SERVER],
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            api_version=(0, 10)
        )
        logger.info("Successfully connected to Kafka.")
        return producer
    except NoBrokersAvailable:
        logger.error(f"Cannot connect to Kafka server at {KAFKA_SERVER}. Please ensure Kafka is running.")
        return None
    except Exception as e:
        logger.error(f"Unexpected error connecting to Kafka: {e}")
        return None


def main():
    """
    Main producer loop: sends alternating fake and real news.
    """
    producer = create_producer()
    if not producer:
        return

    combined_df = load_data_sources(DATA_FILES)
    if combined_df.empty:
        logger.error("No data sources loaded. Exiting.")
        return

    # --- Normalize labels ---
    combined_df["label"] = combined_df["label"].str.strip().str.lower()

    fake_df = combined_df[combined_df["label"] == "fake"].reset_index(drop=True)
    real_df = combined_df[
        (combined_df["label"] == "real") | (combined_df["label"] == "original")
    ].reset_index(drop=True)

    if fake_df.empty or real_df.empty:
        logger.error("Dataset does not contain both 'fake' and 'real/original' labels. Exiting.")
        return

    logger.info(f"Fake samples: {len(fake_df)}, Real/Original samples: {len(real_df)}")

    fake_idx, real_idx = 0, 0
    send_fake = True  # Start with Fake

    logger.info(f"Starting to send alternating Fake/Real news to topic '{KAFKA_TOPIC}'...")

    try:
        while True:
            if send_fake:
                if fake_idx >= len(fake_df):
                    fake_idx = 0  # cycle
                row = fake_df.iloc[fake_idx]
                fake_idx += 1
            else:
                if real_idx >= len(real_df):
                    real_idx = 0
                row = real_df.iloc[real_idx]
                real_idx += 1

            message = {
                "text": row["text"],
                "label": row["label"]
            }

            producer.send(KAFKA_TOPIC, value=message)
            producer.flush()

            logger.info(f"Sent {row['label'].upper()} article: '{row['text'][:60]}...'")

            # Alternate for next round
            send_fake = not send_fake

            time.sleep(SEND_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        logger.info("Producer stopped by user.")
    except Exception as e:
        logger.error(f"Error during production: {e}")
    finally:
        if producer:
            producer.close()
            logger.info("Kafka producer closed.")


if __name__ == "__main__":
    main()
