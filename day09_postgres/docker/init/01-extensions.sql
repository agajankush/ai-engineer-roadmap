-- Runs once, when the database volume is first created.
CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS vector;               -- pgvector: vector type, <-> <=> <#> operators, HNSW / IVFFlat
CREATE EXTENSION IF NOT EXISTS vectorscale CASCADE;  -- pgvectorscale: StreamingDiskANN index
