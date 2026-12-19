clear; close all; clc;
rng(7);

here = fileparts(mfilename('fullpath'));
Robot_video = fullfile(here, '..', 'Robot.mp4');

frames = readSampleFrames(Robot_video, 90, 0.25);
I1 = frames{15};
I2 = frames{55};

% frames selected changed to grayscale
gray1 = toGray(I1);
gray2 = toGray(I2);

[timer1] = tic;  % measure runtime
[c1, R1] = harrisdetection(gray1, 1.2, 0.04, 0.01, 180);  % from first frame Harris corners detected
[c2, R2] = harrisdetection(gray2, 1.2, 0.04, 0.01, 180);  % from second frame Harris corners detected
[d1, xy1] = siftdescriptor(gray1, c1, 16);  % from harris points in frame1 simple SIFT like features extracted
[d2, xy2] = siftdescriptor(gray2, c2, 16);  % from harris points in frame2 simple SIFT like features extracted
matches = matchratio(d1, d2, 0.78);  % using nearest neighbour ratio descriptors matched
timeHarris = toc(timer1);

figure; plotmatch(I1,I2,xy1,xy2,matches,45);
title('Task 2: matched Harris + SIFT-like features');

[crops, labels] = collectColourObjectCrops(frames);
fprintf('BoVW/CNN dataset created: %d cropped object images\n', numel(crops));

% Use the same stratified holdout for the two feature sets.
trainMask = splitCrops(labels);
[timer2] = tic;  % timer for BoVW
[accBase, Hbase, yBase] = bovwExperiment(crops, labels, 50, false, trainMask);  % BoVW classification done using only visual descriptors
timeBase = toc(timer2);

[timer2] = tic;
[accSpatial, Hspatial, ySpatial] = bovwExperiment(crops, labels, 50, true, trainMask);  % BoVW done one more time after spatial coordinates added
timeSpatial = toc(timer2);

result_t = table([accBase;accSpatial], [timeBase;timeSpatial], ...
    'VariableNames', {'Accuracy','Runtime_s'}, ...
    'RowNames', {'BoVW_baseline','BoVW_plus_spatial_coordinates'});
disp(result_t);
% classification accuracy plotted for both before and after the addition of spatial coordinates
figure;
bar([accBase accSpatial]);
ylim([0 1]);
grid on;
set(gca,'XTickLabel',{'Baseline','+ spatial'});
ylabel('Classification accuracy');
title('Task 2 ablation: BoVW accuracy before/after spatial coordinates');

fprintf('Task 2 Harris/matching runtime: %.3f s\n', timeHarris);

function frames = readSampleFrames(videoFile, n, scale)  % reads frames from the video
    v = VideoReader(videoFile);
    T = linspace(0.2, max(0.3, v.Duration-0.2), n);
    frames = cell(n,1);
    for i = 1:n
        v.CurrentTime = min(T(i), v.Duration-0.05);
        frame = im2double(readFrame(v));
        frames{i} = imresize(frame, scale);
    end
end

% rgb image converted to grayscale
function gray = toGray(I)
    if size(I,3)==3
        gray = 0.2989*I(:,:,1) + 0.5870*I(:,:,2) + 0.1140*I(:,:,3);
    else
        gray = I;
    end
    gray = im2double(gray);
end
% detection of harris corner
function [pts, R] = harrisdetection(I, sigma, k, threshFrac, maxPts)
    I = toGray(I);
    dx = [-1 0 1; -2 0 2; -1 0 1] / 8;
    dy = dx';
    Ix = imfilter(I, dx, 'replicate');
    Iy = imfilter(I, dy, 'replicate');
    g = fspecial('gaussian', max(3,2*ceil(3*sigma)+1), sigma);
    Sxx = imfilter(Ix.^2, g, 'replicate');
    Syy = imfilter(Iy.^2, g, 'replicate');
    Sxy = imfilter(Ix.*Iy, g, 'replicate');
    R = (Sxx.*Syy - Sxy.^2) - k*(Sxx + Syy).^2;
    R(R<0)=0;
    mx = imdilate(R, ones(3));
    mask = (R == mx) & (R > threshFrac*max(R(:)));
    [r,c,v] = find(mask.*R);
    [~,ord] = sort(v,'descend');
    ord = ord(1:min(maxPts,numel(ord)));
    pts = [c(ord) r(ord)];
end
% sift descriptors extraction
function [D, xy] = siftdescriptor(I, pts, patch)
    I = toGray(I);
    [gx,gy] = gradient(I);
    magnitude = sqrt(gx.^2 + gy.^2);  % gradient magnitude estimation
    orientation = mod(atan2(gy,gx), 2*pi);  % gradient orientation estimation
    half = patch/2; bins = 8; cellSize = patch/4;
    D = []; xy = [];
    for i=1:size(pts,1)
        x = round(pts(i,1)); y = round(pts(i,2));
        if x-half<1 || y-half<1 || x+half-1>size(I,2) || y+half-1>size(I,1)
            continue;
        end
        M = magnitude(y-half:y+half-1, x-half:x+half-1);
        A = orientation(y-half:y+half-1, x-half:x+half-1);
        globalHist = weightedhisto(A(:), M(:), linspace(0,2*pi,bins+1));  % orientation histogram created for whole patch
        [~,domBin] = max(globalHist);  % finds domain orientation
        domAng = (domBin-1)*(2*pi/bins);
        A = mod(A - domAng, 2*pi);
        vec = [];
        for yy = 1:4
            for xx = 1:4
                rr = (yy-1)*cellSize+1:yy*cellSize;
                cc = (xx-1)*cellSize+1:xx*cellSize;
                h = weightedhisto(A(rr,cc), M(rr,cc), linspace(0,2*pi,bins+1));
                vec = [vec h];
            end
        end
        vec = vec / (norm(vec)+eps);
        vec(vec>0.2) = 0.2;
        vec = vec / (norm(vec)+eps);
        D = [D; vec];
        xy = [xy; x y];
    end
end
% a weighted histogram generated for gradient orientation
function h = weightedhisto(values, weights, edges)
    values = values(:);
    weights = weights(:);
    h = zeros(1, numel(edges)-1);
    for b = 1:numel(h)
        if b < numel(h)
            mask = values >= edges(b) & values < edges(b+1);
        else
            mask = values >= edges(b) & values <= edges(b+1);
        end
        h(b) = sum(weights(mask));
    end
end
% matches the descriptors
function matches = matchratio(D1, D2, ratio)
    matches = [];
    if isempty(D1) || isempty(D2), return; end
    for i=1:size(D1,1)
        d = sum((D2 - D1(i,:)).^2,2);
        [s,idx] = sort(d,'ascend');
        if numel(s) >= 2 && s(1) < ratio^2*s(2)
            matches = [matches; i idx(1)];
        end
    end
end
% plots the feature matches of the two frames
function plotmatch(I1,I2,xy1,xy2,matches,maxShow)
    if isempty(matches), imshow([I1 I2]); return; end
    n = min(maxShow, size(matches,1));
    matches = matches(1:n,:);
    comb = [I1 I2]; imshow(comb); hold on;
    off = size(I1,2);
    for i=1:n
        p1 = xy1(matches(i,1),:);
        p2 = xy2(matches(i,2),:) + [off 0];
        plot([p1(1) p2(1)], [p1(2) p2(2)], 'y-');
        plot(p1(1),p1(2),'ro'); plot(p2(1),p2(2),'go');
    end
end
% the cup and speaker object are cropped and saved
function [crops, labels] = collectColourObjectCrops(frames)
    crops = {}; labels = categorical.empty(0,1);
    for i=1:numel(frames)
        I = frames{i}; HSV = rgb2hsv(I); H = HSV(:,:,1); S = HSV(:,:,2); V = HSV(:,:,3);
        redMask = ((H < 0.05) | (H > 0.94)) & S > 0.25 & V > 0.15;
        blueMask = (H > 0.52 & H < 0.72) & S > 0.25 & V > 0.12;
        redMask = imclose(bwareaopen(redMask,50), strel('disk',4));
        blueMask = imclose(bwareaopen(blueMask,50), strel('disk',4));
        bbR = pickComponentBox(redMask, "largest");
        bbB = pickComponentBox(blueMask, "middle");
        if ~isempty(bbR)
            crop = cropResize(I, bbR, [64 64]);
            crops{end+1} = crop; labels(end+1,1) = categorical("red_cup"); %#ok<AGROW>
        end
        if ~isempty(bbB)
            crop = cropResize(I, bbB, [64 64]);
            crops{end+1} = crop; labels(end+1,1) = categorical("blue_object"); %#ok<AGROW>
        end
    end
end

function bb = pickComponentBox(mask, mode)
    cc = bwconncomp(mask);
    bb = [];
    if cc.NumObjects == 0, return; end
    stats = regionprops(cc,'Area','BoundingBox','Centroid');
    areas = [stats.Area];
    if mode == "middle"
        w = size(mask,2);
        cents = reshape([stats.Centroid],2,[])';
        mid = find(cents(:,1) > 0.30*w & cents(:,1) < 0.75*w);
        if ~isempty(mid)
            [~,j] = max(areas(mid)); idx = mid(j);
        else
            [~,idx] = max(areas);
        end
    else
        [~,idx] = max(areas);
    end
    bb = stats(idx).BoundingBox;
end

function crop = cropResize(I, bb, newSize)
    x1 = max(1, floor(bb(1))-8); y1 = max(1, floor(bb(2))-8);
    x2 = min(size(I,2), ceil(bb(1)+bb(3))+8); y2 = min(size(I,1), ceil(bb(2)+bb(4))+8);
    crop = imresize(I(y1:y2, x1:x2, :), newSize);
end

function [acc, H, y] = bovwExperiment(crops, labels, Kwords, addXY, trainMask)
    n = numel(crops); imgDesc = cell(n,1); allD = [];
    for i=1:n
        G = toGray(crops{i});
        [pts,~] = harrisdetection(G,1,0.04,0.005,80);
        [D,xy] = siftdescriptor(G,pts,16);
        if addXY && ~isempty(D)
            xyN = xy ./ [size(G,2) size(G,1)];
            D = [D 0.35*xyN];
        end
        imgDesc{i} = D;
        if trainMask(i) && ~isempty(D)
            allD = [allD; D]; %#ok<AGROW>
        end
    end
    if size(allD,1) < 2
        warning('Too few descriptors for BoVW. Try recording with sharper texture or increase crop size.');
        H = zeros(n,Kwords); y = labels(:); acc = NaN; return;
    end
    if size(allD,1) > 3500
        allD = allD(randperm(size(allD,1),3500),:);
    end
    Kwords = min(Kwords, size(allD,1));
    C = kmeans(allD, Kwords, 25);
    H = zeros(n,Kwords);
    for i=1:n
        D = imgDesc{i};
        if isempty(D), continue; end
        idx = nearestCentre(D,C);
        H(i,:) = histcounts(idx,1:Kwords+1);
        H(i,:) = H(i,:) / (sum(H(i,:))+eps);
    end
    y = labels(:);
    acc = nearestMeanAccuracy(H,y,trainMask);
end

function C = kmeans(X, K, iters)
    X = X(~any(isnan(X),2),:);
    idx = randperm(size(X,1),K);
    C = X(idx,:);
    for it=1:iters
        a = nearestCentre(X,C);
        for k=1:K
            if any(a==k)
                C(k,:) = mean(X(a==k,:),1);
            else
                C(k,:) = X(randi(size(X,1)),:);
            end
        end
    end
end

function idx = nearestCentre(X,C)
    idx = zeros(size(X,1),1);
    for i=1:size(X,1)
        d = sum((C - X(i,:)).^2,2);
        [~,idx(i)] = min(d);
    end
end

function train = splitCrops(y)
    assert(numel(categories(y)) >= 2, 'Need at least two colour classes.');
    cats = categories(y); train = false(numel(y),1);
    for c=1:numel(cats)
        ind = find(y == cats{c});
        assert(numel(ind) >= 2, 'Need train and test crops for each class.');
        ind = ind(randperm(numel(ind)));
        train(ind(1:max(1,round(0.7*numel(ind))))) = true;
    end
end

function acc = nearestMeanAccuracy(H,y,train)
    cats = categories(y);
    test = ~train;
    if sum(test)==0, acc = NaN; return; end
    proto = zeros(numel(cats),size(H,2));
    for c=1:numel(cats)
        proto(c,:) = mean(H(train & y==cats{c},:),1);
    end
    pred = strings(sum(test),1); j=1;
    for i=find(test)'
        d = sum((proto - H(i,:)).^2,2);
        [~,best] = min(d);
        pred(j) = cats{best}; j=j+1;
    end
    acc = mean(categorical(pred) == y(test));
end
