-- SENTINEL Research Dashboard: minimal analysis result storage.
-- Stores summary metrics only; never store uploaded video bytes, filenames,
-- or personal identifiers in this table.

create table public.analysis_runs (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default now(),
    app_version text not null check (length(app_version) between 1 and 32),

    width integer check (width is null or width > 0),
    height integer check (height is null or height > 0),
    fps double precision check (fps is null or (fps >= 0 and fps <= 1000)),
    frame_count bigint check (frame_count is null or frame_count >= 0),
    duration_seconds double precision check (
        duration_seconds is null or (duration_seconds >= 0 and duration_seconds <= 31536000)
    ),
    file_size_bytes bigint check (file_size_bytes is null or file_size_bytes >= 0),

    sampled_frames integer check (sampled_frames is null or sampled_frames >= 0),
    mean_brightness_0_255 double precision check (
        mean_brightness_0_255 is null or
        (mean_brightness_0_255 >= 0 and mean_brightness_0_255 <= 255)
    ),
    mean_laplacian_variance_sharpness double precision check (
        mean_laplacian_variance_sharpness is null or
        mean_laplacian_variance_sharpness >= 0
    )
);

create index analysis_runs_created_at_idx
    on public.analysis_runs (created_at desc);

-- Default-deny browser roles until an authentication and access policy is reviewed.
alter table public.analysis_runs enable row level security;
revoke all on public.analysis_runs from anon, authenticated;

comment on table public.analysis_runs is
    'Privacy-minimized SENTINEL analysis metrics; no source media, filename, or user identifier.';
