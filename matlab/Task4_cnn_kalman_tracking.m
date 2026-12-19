clear; close all; clc;
rng(7);

here = fileparts(mfilename('fullpath'));
Robot_video = fullfile(here, '..', 'Robot.mp4');

frames = readSampleFrames(Robot_video, 120, 0.25);  % from the video read 120 frames for tracking and creating dataset
dataset = fullfile(here,"object_dataset");  % cropped images stored

% Use the recorded crops if available. Never delete an existing dataset.
if ~isfolder(dataset)
    collectColourObjectCrops(frames, dataset);
end
for className = ["red_cup", "blue_object"]
    if isempty(dir(fullfile(dataset, className, '*.jpg')))
        error('Missing crops for %s. Check the dataset before training.', className);
    end
end

% load cropped images
data_img = imageDatastore(dataset, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');
% before splitting and training the dataset is shuffled
data_img = shuffle(data_img);
labelCount = countEachLabel(data_img);  % counts the number of images in each class
disp(labelCount);
[train, test] = splitEachLabel(data_img, 0.70, 'randomized'); %datste trainiednto 70% and 30% for training
inputSize = [64 64 3];
augment = imageDataAugmenter('RandRotation',[-8 8], 'RandXTranslation',[-6 6], 'RandYTranslation',[-6 6]); %applied small roation and translation to the training images
% an augmented training data store created
train_data = augmentedImageDatastore(inputSize, train, ...
    'DataAugmentation', augment);
% test images resized
test_data = augmentedImageDatastore(inputSize, test);

class_num = numel(categories(data_img.Labels));  % for the final CNN layer number of object class obtained
% CNN for classification defined
layers = [
    imageInputLayer(inputSize)

    convolution2dLayer(3,8,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,16,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer

    fullyConnectedLayer(class_num)
    softmaxLayer
    classificationLayer];
% cnn training options set using adam optimiser
opts = trainingOptions('adam', ...
    'MaxEpochs', 8, ...
    'MiniBatchSize', 16, ...
    'Verbose', false, ...
    'Plots', 'none');
% cnn trained using augmented training images
cnn_train = trainNetwork(train_data, layers, opts);

pred = classify(cnn_train, test_data);
cnnAcc = mean(pred == test.Labels);  % accuracy of cnn classification estimated

fprintf('CNN accuracy = %.2f %%\n', 100*cnnAcc);

% tracks the red cup the detected position smoothed using kalman filter
[rawTrack, kalmanTrack, missRaw, missKalman] = kalmanObjectTracking(frames, "red");
% jitter trajectory before and after kalman filter
jitter_raw = pathJitter(rawTrack);
kalmanJitter = pathJitter(kalmanTrack);
result_table  = table(jitter_raw, kalmanJitter, missRaw, missKalman, cnnAcc, ...
    'VariableNames', {'RawJitter_px','KalmanJitter_px','RawMissingFrames','KalmanMissingFrames','CNNAccuracy'});
disp(result_table);


figure; imshow(frames{1});
hold on;
plot(rawTrack(:,1), rawTrack(:,2), 'rx-', 'LineWidth', 1);
plot(kalmanTrack(:,1), kalmanTrack(:,2), 'go-', 'LineWidth', 1);
legend('Raw detection','Kalman filtered');
title('Task 4 original robotics extension: smoother target tracking');


function frames = readSampleFrames(Robot_video, n, scale)
    v = VideoReader(Robot_video);
    T = linspace(0.2, max(0.3, v.Duration-0.2), n);
    frames = cell(n,1);
    for i = 1:n
        v.CurrentTime = min(T(i), v.Duration-0.05);
        frame = im2double(readFrame(v));
        frames{i} = imresize(frame, scale);
    end
end

function collectColourObjectCrops(frames, datasetFolder)
    redDir = fullfile(datasetFolder,'red_cup');
    blueDir = fullfile(datasetFolder,'blue_object');
    if ~exist(redDir,'dir'), mkdir(redDir); end
    if ~exist(blueDir,'dir'), mkdir(blueDir); end
    redCount = 0;
    blueCount = 0;

    for i = 1:numel(frames)

    I = frames{i};
    HSV = rgb2hsv(I);

    H = HSV(:,:,1);
    S = HSV(:,:,2);
    V = HSV(:,:,3);

    [hImg,wImg,~] = size(I);
    [X,Y] = meshgrid(1:wImg,1:hImg);

    redMask = ((H < 0.045) | (H > 0.95)) & S > 0.32 & V > 0.12;
    redMask = redMask & X > 0.30*wImg & X < 0.72*wImg & ...
                        Y > 0.25*hImg & Y < 0.85*hImg;

    blueMask = (H > 0.54 & H < 0.72) & S > 0.28 & V > 0.10;
    blueMask = blueMask & X > 0.52*wImg & X < 0.95*wImg & ...
                          Y > 0.20*hImg & Y < 0.85*hImg;

    redMask = imclose(bwareaopen(redMask,40), strel('disk',4));
    blueMask = imclose(bwareaopen(blueMask,40), strel('disk',4));

    bbR = pickBestObjectBox(redMask, "red", size(I));
    bbB = pickBestObjectBox(blueMask, "blue", size(I));

    if ~isempty(bbR)
        redCount = redCount + 1;
        crop = cropResize(I, bbR, [64 64]);
        imwrite(crop, fullfile(redDir, sprintf('red_%03d.jpg', redCount)));
    end

    if ~isempty(bbB)
        blueCount = blueCount + 1;
        crop = cropResize(I, bbB, [64 64]);
        imwrite(crop, fullfile(blueDir, sprintf('blue_%03d.jpg', blueCount)));
    end

    end

fprintf('Created %d red cup crops and %d blue object crops.\n', redCount, blueCount);

end

function bb = pickBestObjectBox(mask, colourName, imageSize)
cc = bwconncomp(mask);
bb = [];

if cc.NumObjects == 0
    return;
end

stats = regionprops(cc,'Area','BoundingBox','Centroid');

hImg = imageSize(1);
wImg = imageSize(2);

bestScore = -inf;
bestIdx = [];

for k = 1:numel(stats)

    area = stats(k).Area;
    box = stats(k).BoundingBox;
    cen = stats(k).Centroid;

    width = box(3);
    height = box(4);
    aspect = width / max(height, eps);

    valid = area > 25 && area < 0.08*hImg*wImg && ...
            width > 4 && height > 5 && ...
            aspect > 0.20 && aspect < 3.50;

    if ~valid
        continue;
    end

    if colourName == "red"
        centreBias = -0.002*(cen(1)-0.50*wImg)^2 ...
                     -0.002*(cen(2)-0.50*hImg)^2;
    else
        centreBias = -0.002*(cen(1)-0.75*wImg)^2 ...
                     -0.002*(cen(2)-0.50*hImg)^2;
    end

    score = area + centreBias;

    if score > bestScore
        bestScore = score;
        bestIdx = k;
    end

end

if ~isempty(bestIdx)
    bb = stats(bestIdx).BoundingBox;
end

end


function crop = cropResize(I, bb, newSize)
    x1 = max(1, floor(bb(1))-8); y1 = max(1, floor(bb(2))-8);
    x2 = min(size(I,2), ceil(bb(1)+bb(3))+8); y2 = min(size(I,1), ceil(bb(2)+bb(4))+8);
    crop = imresize(I(y1:y2, x1:x2, :), newSize);
end

function [rawTrack, kalmanTrack, missRaw, missKalman] = kalmanObjectTracking(frames, colourName)
    n = numel(frames); rawTrack = nan(n,2); kalmanTrack = nan(n,2);
    A = [1 0 1 0; 0 1 0 1; 0 0 1 0; 0 0 0 1];
    H = [1 0 0 0; 0 1 0 0];
    Q = eye(4)*0.8; Rn = eye(2)*20; P = eye(4)*50; x = [0;0;0;0];
    started = false; missKalman = 0;
    for i=1:n
        z = detectColourCentre(frames{i}, colourName);
        if ~any(isnan(z))
            rawTrack(i,:) = z;
            if ~started
                x = [z(1); z(2); 0; 0]; started = true;
            end
        end
        if started
            x = A*x; P = A*P*A' + Q;
            if ~any(isnan(z))
                y = z(:) - H*x;
                S = H*P*H' + Rn;
                Kgain = P*H'/S;
                x = x + Kgain*y;
                P = (eye(4)-Kgain*H)*P;
            else
                missKalman = missKalman + 1;
            end
            kalmanTrack(i,:) = x(1:2)';
        end
    end
    missRaw = sum(any(isnan(rawTrack),2));
end

function z = detectColourCentre(I, colourName)
    HSV = rgb2hsv(I); H = HSV(:,:,1); S = HSV(:,:,2); V = HSV(:,:,3);
    [hImg,wImg,~] = size(I);
    [X,Y] = meshgrid(1:wImg,1:hImg);

    if colourName == "red"
        mask = ((H < 0.05) | (H > 0.94)) & S > 0.28 & V > 0.16;
        mask = mask & X > 0.23*wImg & X < 0.90*wImg & Y > 0.22*hImg & Y < 0.82*hImg;
    else
        mask = (H > 0.52 & H < 0.72) & S > 0.25 & V > 0.12;
        mask = mask & X > 0.20*wImg & X < 0.95*wImg & Y > 0.18*hImg & Y < 0.85*hImg;
    end

    mask = imclose(bwareaopen(mask,35), strel('disk',4));
    cc = bwconncomp(mask);
    z = [NaN NaN];
    if cc.NumObjects == 0, return; end

    stats = regionprops(cc,'Area','BoundingBox','Centroid');
    bestScore = -inf; bestCentroid = [];
    for k = 1:numel(stats)
        bb = stats(k).BoundingBox;
        cen = stats(k).Centroid;
        area = stats(k).Area;
        aspect = bb(3) / max(bb(4),eps);

        valid = area > 25 && area < 0.08*hImg*wImg && ...
                bb(3) > 4 && bb(4) > 6 && aspect > 0.20 && aspect < 3.5;
        if ~valid, continue; end

        centreBias = -0.002*(cen(1)-0.55*wImg)^2 -0.002*(cen(2)-0.48*hImg)^2;
        score = area + centreBias;
        if score > bestScore
            bestScore = score;
            bestCentroid = cen;
        end
    end

    if ~isempty(bestCentroid)
        z = bestCentroid;
    end
end

function j = pathJitter(track)
    good = ~any(isnan(track),2);
    p = track(good,:);
    if size(p,1)<3, j = NaN; return; end
    v = diff(p);
    j = mean(sqrt(sum(diff(v).^2,2)),'omitnan');
end
