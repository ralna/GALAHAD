function run_tests
% Run the package tests listed in src/matlab/test_galahad_all.m, one at a
% time, and fail if any of them fails or raises an error.
%
% Each test_galahad_<package>.m is a script; a test fails if it raises an
% error or, when it leaves the inform structure of its last solve in the
% workspace (most clear it on exit), if inform.status is nonzero; it is
% skipped if that status is -29 (GALAHAD_unavailable_option).
%
% The tests are run here rather than through test_galahad_all, so that the
% error each one raises is reported, and so that, should a package crash
% Matlab, the log shows which one it was. They run from src/matlab, where
% the function files that they pass to the solvers live.

all = fileread(which('test_galahad_all'));
packages = regexp(all, '(?m)^\s*test_galahad_(\w+)\s*$', 'tokens');
packages = unique(cellfun(@(c) c{1}, packages, 'UniformOutput', false), ...
                  'stable');

failed = {};
skipped = 0;
for i = 1:numel(packages)
    package = packages{i};
    fprintf('******* Testing %s *******\n', upper(package));
    [ok, message] = run_one(['test_galahad_' package]);
    if ok && isempty(message)
        fprintf('******* %s: ok\n', upper(package));
    elseif ok
        fprintf('******* %s: skipped: %s\n', upper(package), message);
        skipped = skipped + 1;
    else
        fprintf('******* %s: FAILED: %s\n', upper(package), message);
        failed{end + 1} = upper(package); %#ok<AGROW>
    end
end

fprintf('\n%d of %d package tests passed, %d skipped\n', ...
        numel(packages) - numel(failed) - skipped, numel(packages), skipped);
if ~isempty(failed)
    error('failed: %s', strjoin(failed, ', '));
end
end

function [ok, message] = run_one(test)
% Run the test script in a workspace of its own and check inform.status.
% The scripts clear variables, so nothing set before eval is relied on.
try
    eval(test);
    if exist('inform', 'var') && inform.status == -29
        % GALAHAD_unavailable_option: the package needs an optional
        % solver (for example from HSL) that is not in this build
        ok = true;
        message = 'needs an optional solver that is not in this build';
    elseif exist('inform', 'var') && inform.status ~= 0
        ok = false;
        message = sprintf('inform.status = %d', inform.status);
    else
        ok = true;
        message = '';
    end
catch exception
    ok = false;
    message = exception.message;
end
end
