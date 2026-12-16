CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS photos (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    taken_at DATE NOT NULL,
    path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    enqueued_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS kiyafet (
    id BIGSERIAL PRIMARY KEY,
    kullanici_id BIGINT NOT NULL,
    grup TEXT NOT NULL,
    kategori TEXT,
    tur TEXT,
    renk TEXT,
    stil TEXT,
    fiyat NUMERIC,
    kumas TEXT,
    kesit_url TEXT
);

CREATE TABLE IF NOT EXISTS gorunum (
    id BIGSERIAL PRIMARY KEY,
    kiyafet_id BIGINT NOT NULL REFERENCES kiyafet(id),
    foto_id BIGINT NOT NULL REFERENCES photos(id),
    kullanici_id BIGINT NOT NULL,
    grup TEXT NOT NULL,
    tarih DATE,
    vektor vector(768) NOT NULL
);

CREATE INDEX IF NOT EXISTS gorunum_kullanici_grup ON gorunum (kullanici_id, grup);
CREATE INDEX IF NOT EXISTS photos_status ON photos (status);
