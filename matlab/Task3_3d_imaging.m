clear; close all; clc;
rng(7);

here = fileparts(mfilename('fullpath'));
Robot_video = fullfile(here, '..', 'Robot.mp4');

frames = readSampleFrames(Robot_video, 90, 0.25);
I1 = frames{15};
I2 = frames{55};

left_Grayimg = imresize(toGray(frames{35}), 0.35);  % grayscale video frame used as left image for synthetic stereo
b = 0.10;  % stereo baseline in meters
focal_length = 0.9 * size(left_Grayimg,2);  % approximate focal length
trueShift = 12;
right_img = zeros(size(left_Grayimg));  % create synthetic right image
right_img(:,1:end-trueShift) = left_Grayimg(:,trueShift+1:end);

[t1] = tic;  % disparity calculation timer
d_map = blockdispmap(left_Grayimg, right_img, 24, 5);  % estimates disparity by using block matching
timeDisp = toc(t1);
z_map = focal_length * b ./ d_map;  % disparity converted to depth
z_map(d_map <= 0) = NaN;

figure; imagesc(d_map); axis image; colorbar; title('Task 3: disparity map');
figure; imagesc(z_map); axis image; colorbar; title('Task 3: depth map, Z = fB/d');

c_depth = median(z_map(~isnan(z_map)),'omitnan'); %median valid depth estimated as simple numerical result
fprintf('Median synthetic depth estimate = %.3f m, disparity runtime = %.3f s\n', c_depth, timeDisp);

images = getPhotometricImages(frames, fullfile(here,"photometric_frames"));  % loads photometric images
light_direction = [0 0 1; 0.5 0.2 1; -0.4 0.3 1];
light_direction = light_direction ./ vecnorm(light_direction,2,2);  % light direction normalized
[normalImg, albedoImg] = photometricstereo(images, light_direction);  % estimate surface normals and albedo
figure; imshow(albedoImg,[]); title('Task 3: photometric stereo albedo');
figure; imshow((normalImg+1)/2); title('Task 3: surface normals visualised as RGB');

[ptsA,~] = harrisStudent(toGray(frames{10}),1.2,0.04,0.01,220);  % finds harris point in the first sfm frame
[ptsB,~] = harrisStudent(toGray(frames{70}),1.2,0.04,0.01,220);  % finds the points in the second frame
[DA, xyA] = siftLikeStudent(toGray(frames{10}), ptsA, 16);  % from the first set of feature points sift descriptors extracted
[DB, xyB] = siftLikeStudent(toGray(frames{70}), ptsB, 16);  % from the second set of feature points sift descriptors extracted
M = matchRatioStudent(DA,DB,0.80);
if size(M,1) >= 12
    x1 = xyA(M(:,1),:); x2 = xyB(M(:,2),:);
    F = eightPoint(x1, x2);
    [hh,ww] = size(toGray(frames{10}));
    Ksfm = [0.9*ww 0 ww/2; 0 0.9*ww hh/2; 0 0 1];
    E = Ksfm' * F * Ksfm;
    [Rsfm, tsfm] = decomposeEssential(E, Ksfm, x1, x2);
    Xsfm = linear_triangulation(Ksfm*[eye(3) zeros(3,1)], Ksfm*[Rsfm tsfm], x1(1:min(80,end),:), x2(1:min(80,end),:));
    figure; scatter3(Xsfm(:,1), Xsfm(:,2), Xsfm(:,3), 18, 'filled'); grid on; axis equal;
    xlabel('X'); ylabel('Y'); zlabel('Z'); title('Task 3: simple sparse SfM reconstruction');

else
    warning('Too few matches for the two-view reconstruction.');
end

function frames = readSampleFrames(videoFile, n, scale)
    v = VideoReader(videoFile);
    T = linspace(0.2, max(0.3, v.Duration-0.2), n);
    frames = cell(n,1);
    for i = 1:n
        v.CurrentTime = min(T(i), v.Duration-0.05);
        frame = im2double(readFrame(v));
        frames{i} = imresize(frame, scale);
    end
end
% converts to gray
function G = toGray(I)
    if size(I,3)==3
        G = 0.2989*I(:,:,1) + 0.5870*I(:,:,2) + 0.1140*I(:,:,3);
    else
        G = I;
    end
    G = im2double(G);
end
% disparity estimated using simple block matching
function D = blockdispmap(L,R,maxD,win)
    L = im2double(L); R = im2double(R);
    [h,w] = size(L); r = floor(win/2); D = zeros(h,w);
    for y = 1+r:h-r
        for x = 1+maxD+r:w-r
            blockL = L(y-r:y+r,x-r:x+r);
            bestCost = inf; bestD = 0;
            for d = 0:maxD
                blockR = R(y-r:y+r,x-d-r:x-d+r);
                cost = sum(abs(blockL(:)-blockR(:)));
                if cost < bestCost
                    bestCost = cost; bestD = d;
                end
            end
            D(y,x) = bestD;
        end
    end
end
% real photmetric image loaded
function photoImgs = getPhotometricImages(frames, photoFolder)
    if nargin < 2
        photoFolder = "photometric_frames";
    end

    if exist(photoFolder,'dir')
        files = [dir(fullfile(photoFolder,'*.jpg')); ...
                 dir(fullfile(photoFolder,'*.jpeg')); ...
                 dir(fullfile(photoFolder,'*.png'))];
        [~, order] = sort({files.name});
        files = files(order);
        if numel(files) >= 3
            I0 = im2double(imread(fullfile(photoFolder, files(1).name)));
            I0 = imresize(toGray(I0), [160 NaN]);
            photoImgs = zeros(size(I0,1), size(I0,2), 3);
            photoImgs(:,:,1) = I0;
            for i = 2:3
                Ii = im2double(imread(fullfile(photoFolder, files(i).name)));
                photoImgs(:,:,i) = imresize(toGray(Ii), [size(I0,1) size(I0,2)]);
            end
            fprintf('Photometric stereo: using real images from %s\n', photoFolder);
            return;
        end
    end

    ids = [20 35 50];
    small = imresize(frames{ids(1)}, [160 NaN]);
    photoImgs = zeros(size(toGray(small),1), size(toGray(small),2), 3);
    for i=1:3
        photoImgs(:,:,i) = imresize(toGray(frames{ids(i)}), [size(photoImgs,1) size(photoImgs,2)]);
    end
    fprintf('Photometric stereo: no real light frames found, using video-frame fallback.\n');
end
% estimate surface noramls and albedo
function [Nimg, albedo] = photometricstereo(photoImgs, Light)
    [h,w,~] = size(photoImgs);
    I = reshape(photoImgs, [], 3)';
    G = pinv(Light) * I;
    al = sqrt(sum(G.^2,1)) + eps;
    N = G ./ al;
    Nimg = reshape(N',h,w,3);
    albedo = reshape(al,h,w);
    albedo = mat2gray(albedo);
end
% finds the harris points
function [pts, R] = harrisStudent(I, sigma, k, threshFrac, maxPts)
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
% simple sift extraction
function [D, xy] = siftLikeStudent(I, pts, patch)
    I = toGray(I);
    [gx,gy] = gradient(I);
    mag = sqrt(gx.^2 + gy.^2);
    ang = mod(atan2(gy,gx), 2*pi);
    half = patch/2; bins = 8; cellSize = patch/4;
    D = []; xy = [];
    for i=1:size(pts,1)
        x = round(pts(i,1)); y = round(pts(i,2));
        if x-half<1 || y-half<1 || x+half-1>size(I,2) || y+half-1>size(I,1)
            continue;
        end
        M = mag(y-half:y+half-1, x-half:x+half-1);
        A = ang(y-half:y+half-1, x-half:x+half-1);
        globalHist = weightedHistStudent(A(:), M(:), linspace(0,2*pi,bins+1));
        [~,domBin] = max(globalHist);
        domAng = (domBin-1)*(2*pi/bins);
        A = mod(A - domAng, 2*pi);
        vec = [];
        for yy = 1:4
            for xx = 1:4
                rr = (yy-1)*cellSize+1:yy*cellSize;
                cc = (xx-1)*cellSize+1:xx*cellSize;
                h = weightedHistStudent(A(rr,cc), M(rr,cc), linspace(0,2*pi,bins+1));
                vec = [vec h]; %#ok<AGROW>
            end
        end
        vec = vec / (norm(vec)+eps);
        vec(vec>0.2) = 0.2;
        vec = vec / (norm(vec)+eps);
        D = [D; vec]; %#ok<AGROW>
        xy = [xy; x y]; %#ok<AGROW>
    end
end
% generates weighted histogram
function h = weightedHistStudent(values, weights, edges)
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

function matches = matchRatioStudent(D1, D2, ratio)
    matches = [];
    if isempty(D1) || isempty(D2), return; end
    for i=1:size(D1,1)
        d = sum((D2 - D1(i,:)).^2,2);
        [s,idx] = sort(d,'ascend');
        if numel(s) >= 2 && s(1) < ratio^2*s(2)
            matches = [matches; i idx(1)]; %#ok<AGROW>
        end
    end
end

function F = eightPoint(x1,x2)
    [x1n,T1] = norm2d(x1); [x2n,T2] = norm2d(x2);
    n = size(x1n,1); A = zeros(n,9);
    for i=1:n
        X = x1n(i,1); Y = x1n(i,2); xp = x2n(i,1); yp = x2n(i,2);
        A(i,:) = [xp*X xp*Y xp yp*X yp*Y yp X Y 1];
    end
    [~,~,V] = svd(A,0);
    F = reshape(V(:,end),3,3)';
    [U,S,V] = svd(F); S(3,3)=0; F = U*S*V';
    F = T2' * F * T1;
    F = F / norm(F);
end

function [xn,T] = norm2d(x)
    mu = mean(x,1); s = sqrt(2) / mean(sqrt(sum((x-mu).^2,2)));
    T = [s 0 -s*mu(1); 0 s -s*mu(2); 0 0 1];
    xh = [x ones(size(x,1),1)]';
    xx = T*xh; xn = [xx(1,:)./xx(3,:); xx(2,:)./xx(3,:)]';
end

function [Rbest,tbest] = decomposeEssential(E,K,x1,x2)
    [U,~,V] = svd(E);
    if det(U*V') < 0, V = -V; end
    W = [0 -1 0; 1 0 0; 0 0 1];
    Rs = cat(3, U*W*V', U*W'*V');
    ts = [U(:,3), -U(:,3)];
    best = -inf; Rbest = Rs(:,:,1); tbest = ts(:,1);
    P1 = K*[eye(3) zeros(3,1)];
    for r=1:2
        for t=1:2
            P2 = K*[Rs(:,:,r) ts(:,t)];
            X = linear_triangulation(P1,P2,x1(1:min(40,end),:),x2(1:min(40,end),:));
            z1 = X(:,3);
            X2 = (Rs(:,:,r)*X' + ts(:,t))';
            score = sum(z1>0 & X2(:,3)>0);
            if score > best
                best = score; Rbest = Rs(:,:,r); tbest = ts(:,t);
            end
        end
    end
end

function X = linear_triangulation(P1,P2,x1,x2)
    n = size(x1,1); X = zeros(n,3);
    for i=1:n
        A = [x1(i,1)*P1(3,:)-P1(1,:);
             x1(i,2)*P1(3,:)-P1(2,:);
             x2(i,1)*P2(3,:)-P2(1,:);
             x2(i,2)*P2(3,:)-P2(2,:)];
        [~,~,V] = svd(A);
        Xh = V(:,end); X(i,:) = Xh(1:3)'/Xh(4);
    end
end
