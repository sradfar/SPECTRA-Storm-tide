clear; close all; clc

% =========================================================================
% DOWNLOAD_OBS — run on the LOGIN NODE
%
% Loads gauge_info from model_peaks.mat, then downloads NOAA hourly water
% level data for every matched gauge for every ETC season (Oct-Mar).
%
% Three time series are saved per gauge-season:
%   tide       = NOAA predicted tide          (hourly, MSL, metres)
%   surge      = hourly_height - predictions  (detided observed surge)
%   storm_tide = hourly_height                (total observed water level)
%
% NOTE: NOAA API field names differ by product:
%   hourly_height  -> response.data        (structs with .t and .v)
%   predictions    -> response.predictions (structs with .t and .v)
%
% Output: OUTPUT_BASE/obs_data/{gauge_id}/{gauge_id}_{yr}_{yr+1}.csv
%         Columns: time, tide, surge, wl
%
% Safe to interrupt and re-run — already downloaded files are skipped.
% =========================================================================

OUTPUT_BASE = getenv('SPECTRA_WORK_DIR');
obs_dir     = fullfile(OUTPUT_BASE, 'obs_data');

% ── Load gauge info ───────────────────────────────────────────────────────
load(fullfile(OUTPUT_BASE, 'model_peaks.mat'), 'gauge_info');
fprintf('Loaded %d matched gauges\n', length(gauge_info));

if ~exist(obs_dir, 'dir'), mkdir(obs_dir); end

seasons  = 1979:2014;
n_gauges = length(gauge_info);
n_total  = n_gauges * length(seasons);
n_done   = 0;
n_skip   = 0;
n_fail   = 0;

fprintf('Total gauge-seasons: %d (%d gauges x %d seasons)\n\n', ...
        n_total, n_gauges, length(seasons));

% =========================================================================
% DOWNLOAD LOOP
% =========================================================================
for g = 1:n_gauges

    gid  = gauge_info(g).id;
    gdir = fullfile(obs_dir, gid);
    if ~exist(gdir, 'dir'), mkdir(gdir); end

    for yr = seasons

        out_csv = fullfile(gdir, sprintf('%s_%d_%d.csv', gid, yr, yr+1));

        if exist(out_csv, 'file')
            n_skip = n_skip + 1;
            n_done = n_done + 1;
            continue
        end

        % Season window: 25-Oct-yr to 31-Mar-(yr+1)
        t_start = sprintf('%d1025', yr);
        t_end   = sprintf('%d0331', yr+1);

        % ── Fetch observed hourly water level (storm tide) ────────────────
        obs  = fetch_noaa_hourly(gid, 'hourly_height', t_start, t_end, '',           'data');

        % ── Fetch predicted tide — interval=h for hourly output ───────────
        pred = fetch_noaa_hourly(gid, 'predictions',   t_start, t_end, '&interval=h', 'predictions');

        n_done = n_done + 1;
        if mod(n_done, 50) == 0
            fprintf('  [%d / %d]  gauge %s  season %d_%d\n', ...
                    n_done, n_total, gid, yr, yr+1);
        end

        % ── Compute all three columns on common timestamps ────────────────
        out_time   = datetime.empty(0,1);
        out_tide   = double.empty(0,1);
        out_surge  = double.empty(0,1);
        out_wl     = double.empty(0,1);

        if ~isempty(obs) && ~isempty(pred)
            [common_t, ia, ib] = intersect(obs.time, pred.time);
            if ~isempty(common_t)
                out_time  = common_t;
                out_tide  = pred.wl(ib);            % predicted tide
                out_wl    = obs.wl(ia);             % storm tide (total wl)
                out_surge = obs.wl(ia) - pred.wl(ib);  % detided surge
            end
        end

        % ── Write CSV ─────────────────────────────────────────────────────
        fid = fopen(out_csv, 'w');
        fprintf(fid, 'time,tide,surge,wl\n');
        if ~isempty(out_time)
            for k = 1:length(out_time)
                % Write row only if at least storm tide is valid
                if ~isnan(out_wl(k))
                    fprintf(fid, '%s,%.4f,%.4f,%.4f\n', ...
                            datestr(out_time(k), 'yyyy-mm-dd HH:MM'), ...
                            out_tide(k), ...
                            out_surge(k), ...
                            out_wl(k));
                end
            end
        else
            n_fail = n_fail + 1;
        end
        fclose(fid);

    end % seasons
end % gauges

fprintf('\nDownload complete.\n');
fprintf('  Total:   %d\n',   n_done);
fprintf('  Skipped: %d (already existed)\n', n_skip);
fprintf('  Failed:  %d (no data from NOAA)\n', n_fail);
fprintf('  Saved to: %s\n',  obs_dir);


% =========================================================================
% LOCAL FUNCTION
% =========================================================================

function obs = fetch_noaa_hourly(gauge_id, product, t_start_str, t_end_str, ...
                                  extra_params, data_field)
% Fetches hourly NOAA CO-OPS data for a given product.
%   product      : 'hourly_height' or 'predictions'
%   extra_params : additional URL string e.g. '&interval=h', or ''
%   data_field   : top-level response field: 'data' or 'predictions'
% Returns struct with .time (datetime) and .wl (double), or [] on failure.

    obs = [];
    url = ['https://api.tidesandcurrents.noaa.gov/api/prod/datagetter' ...
           '?product='    product      ...
           '&begin_date=' t_start_str  ...
           '&end_date='   t_end_str    ...
           '&datum=NAVD'               ...
           '&station='    gauge_id    ...
           '&time_zone=GMT'           ...
           '&units=metric'            ...
           '&application=ETC_reanalysis' ...
           '&format=json'             ...
           extra_params               ];
    try
        response = webread(url, weboptions('Timeout', 60));
        if ~isfield(response, data_field), return; end
        raw = response.(data_field);
        if isempty(raw), return; end

        t  = datetime({raw.t}, 'InputFormat', 'yyyy-MM-dd HH:mm')';
        wl = str2double({raw.v})';

        valid    = ~isnat(t) & ~isnan(wl);
        obs.time = t(valid);
        obs.wl   = wl(valid);
    catch
    end
end
