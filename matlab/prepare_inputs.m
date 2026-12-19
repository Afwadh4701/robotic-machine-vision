% Unpack the bundled calibration, lighting and classification examples once.
% Keep local changes intact if any destination folder already exists.
here = fileparts(mfilename('fullpath'));
inputs = ["chessboard_frames", "photometric_frames", "object_dataset"];
expected = [11, 3, 204];
present = isfolder(fullfile(here,inputs));
if ~any(present)
    unzip(fullfile(here, 'tabletop-inputs.zip'), here);
elseif ~all(present)
    error('Partial input folders detected. Preserve local work and use a clean checkout.');
end
for i = 1:numel(inputs)
    entries = dir(fullfile(here,inputs(i),'**','*.jpg'));
    if numel(entries) ~= expected(i)
        error('Expected %d JPEGs under %s. Check your input folders.',expected(i),inputs(i));
    end
end
disp('Ready: 11 calibration photos, 3 lighting photos and 204 object crops.');
