clear; close all; clc

% =========================================================================
% SAVE_GAUGES — run ONCE on the login node before submitting S1 to Slurm
%
% Fetches NOAA gauge station metadata (names, coordinates — no obs data)
% and saves it to gauges_raw.mat. S1 loads this file instead of calling
% the API, so S1 needs zero internet access on the compute node.
%
% Usage (login node):
%   matlab -nodisplay -nosplash -r "cd('<script_dir>'); save_gauge_metadata; exit"
% =========================================================================

OUTPUT_BASE = getenv('SPECTRA_WORK_DIR');

fprintf('Fetching NOAA gauge metadata ...\n');

url = ['https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/' ...
       'stations.json?type=waterlevels&units=metric'];
try
    data = webread(url, weboptions('Timeout', 30));
    raw  = data.stations;
    gauges_raw = struct('id',{}, 'name',{}, 'state',{}, 'lat',{}, 'lon',{});
    for i = 1:length(raw)
        s = raw(i);
        gauges_raw(end+1).id    = s.id;   %#ok<AGROW>
        gauges_raw(end).name    = s.name;
        gauges_raw(end).state   = s.state;
        gauges_raw(end).lat     = s.lat;
        gauges_raw(end).lon     = s.lng;
    end
    fprintf('  %d gauges fetched\n', length(gauges_raw));
catch ME
    error('Failed to fetch NOAA gauge list: %s', ME.message);
end

if ~exist(OUTPUT_BASE, 'dir')
    mkdir(OUTPUT_BASE);
end

out_mat = fullfile(OUTPUT_BASE, 'gauges_raw.mat');
save(out_mat, 'gauges_raw');
fprintf('Saved to %s\n', out_mat);
