clear; close all; clc;
rng(7);

here = fileparts(mfilename('fullpath'));
Robot_video = fullfile(here, '..', 'Robot.mp4');

frames = readSampleFrames(Robot_video, 90, 0.25);  % frames are resized to make processing faster
I1 = frames{15};
I2 = frames{55};
% pinhole camera parameters
focal_length = 0.008;
Pixels = 10e-6;
resolution = [1024 1024];
centre_x = resolution(1)/2; centre_y = resolution(2)/2;
K = [focal_length/Pixels 0 centre_x; 0 focal_length/Pixels centre_y; 0 0 1];  % generate intrinsic camera matrix
R = eye(3);
t = [0;0;1.20];
P = K * [R t];  % projectionmatrix generated

disp('Projection matrix P = K[R|t] is:');
disp(P);
% camera model using rvc3
Camera = CentralCamera('focal', focal_length, 'pixel', Pixels, 'resolution', resolution, 'centre', [centre_x centre_y]);
disp('RVC3 CentralCamera model');
disp(Camera);

s = 0.2;
[Xc,Yc,Zc] = ndgrid([-s s],[-s s],[-s s]);  % generate 8 corner points
cube3D = [Xc(:) Yc(:) Zc(:)]';
Ideal_uv = projectManual(cube3D, K, R, t);  % 3D cube projected into 2D

k1 = -0.2; p1 = 0.001; p2 = 0.001;  % parameter for lens distortion
Distorted_uv = distortPointsManual(Ideal_uv, K, k1, p1, p2);
Corrected_uv = undistortPointsIter(Distorted_uv, K, k1, p1, p2, 8);

figure; hold on; grid on; axis equal; set(gca,'YDir','reverse');
h1 = plotCube2D(Ideal_uv,'k-',1.8);
h2 = plotCube2D(Distorted_uv,'r--',1.8);
h3 = plotCube2D(Corrected_uv,'b:',2.2);
legend([h1 h2 h3], {'Ideal','Distorted','Corrected'}, 'Location','northeast');
title('Task 1: cube projection and distortion correction');

resized_img = imresize(I1,[360 NaN]);  % one frame from the video
[h,w,~] = size(resized_img);
Kvid = [0.9*w 0 w/2; 0 0.9*w h/2; 0 0 1];
distorted_img = warpRadialImage(resized_img, Kvid, k1, p1, p2, true);  % artificial distortion applied to the video frame
corrected_img = warpRadialImage(distorted_img, Kvid, k1, p1, p2, false);  % distorted video frame corrected
figure;
subplot(1,3,1); imshow(resized_img); title('Original video frame');
subplot(1,3,2); imshow(distorted_img); title('Added distortion');
subplot(1,3,3); imshow(corrected_img); title('Corrected');

fScale = [0.7 0.9 1.0 1.1 1.3];  % focal length scale
err = zeros(size(fScale));
for i = 1:numel(fScale)
    K2 = K; K2(1,1) = K(1,1)*fScale(i); K2(2,2) = K(2,2)*fScale(i);
    uv2 = projectManual(cube3D, K2, R, t);
    err(i) = mean(sqrt(sum((uv2 - Ideal_uv).^2,2)));
end
T_task1 = table(fScale(:), err(:), 'VariableNames', {'FocalScale','MeanReprojectionError_px'});
disp(T_task1);
figure; plot(fScale,err,'o-'); xlabel('Focal length scale'); ylabel('Mean reprojection error (px)');
title('Task 1 ablation: focal length change'); grid on;


calibFolder = fullfile(here,"chessboard_frames");
if exist(calibFolder,'dir')
    chess_img = imageDatastore(calibFolder);
    [imagePoints, boardSize, imagesUsed] = detectCheckerboardPoints(chess_img.Files);  % detects the corner points from the images
    if nnz(imagesUsed) < 3
        warning('Fewer than three usable checkerboards. Skipping phone calibration.');
        return;
    end
    fprintf('Checkerboard board size detected: %d x %d\n', boardSize(1), boardSize(2));
    fprintf('Number of calibration images used: %d\n', sum(imagesUsed));

    square_size = 34;  % measured size of the square
    worldPoints = generateCheckerboardPoints(boardSize, square_size);

    usedFiles = chess_img.Files(imagesUsed);  % images which was detected kept
    if isempty(usedFiles)
        warning('No checkerboard images were detected. Calibration skipped.');
    else
        Ical = imread(usedFiles{1});
        params = estimateCameraParameters(imagePoints, worldPoints, ...
            'ImageSize', [size(Ical,1) size(Ical,2)]); % phone camera parameteres evaluated
        K_phone = params.IntrinsicMatrix';

        disp('Estimated phone intrinsic matrix K:');
        disp(K_phone);

        figure;
        showReprojectionErrors(params);
        title('Task 1: phone calibration reprojection error');

    end
else
    fprintf('No chessboard_frames\n');
end

function frames = readSampleFrames(videoFile, n, scale)  % function to read equally spaced frames
    v = VideoReader(videoFile);
    T = linspace(0.2, max(0.3, v.Duration-0.2), n);
    frames = cell(n,1);
    for i = 1:n
        v.CurrentTime = min(T(i), v.Duration-0.05);
        frame = im2double(readFrame(v));
        frames{i} = imresize(frame, scale);
    end
end

function uv = projectManual(X, K, R, t)  % 3d points projected into 2d image coordinated with pinhole camera
    Xc = R*X + t;
    x = K * Xc;
    uv = [x(1,:)./x(3,:); x(2,:)./x(3,:)]';
end

function uvd = distortPointsManual(uv, K, k1, p1, p2)  % radial and tangential distortion applied to projected image points
    fx = K(1,1); fy = K(2,2); cx = K(1,3); cy = K(2,3);
    x = (uv(:,1)-cx)/fx; y = (uv(:,2)-cy)/fy;
    r2 = x.^2 + y.^2;
    xd = x.*(1+k1*r2) + 2*p1.*x.*y + p2.*(r2 + 2*x.^2);
    yd = y.*(1+k1*r2) + p1.*(r2 + 2*y.^2) + 2*p2.*x.*y;
    uvd = [fx*xd + cx, fy*yd + cy];
end

function uv = undistortPointsIter(uvd, K, k1, p1, p2, iters)  % from the distorted points corrected image points estimated
    fx = K(1,1); fy = K(2,2); cx = K(1,3); cy = K(2,3);
    xd = (uvd(:,1)-cx)/fx; yd = (uvd(:,2)-cy)/fy;
    x = xd; y = yd;
    for i=1:iters
        r2 = x.^2 + y.^2;
        dx = 2*p1.*x.*y + p2.*(r2 + 2*x.^2);
        dy = p1.*(r2 + 2*y.^2) + 2*p2.*x.*y;
        scale = 1 + k1*r2;
        x = (xd - dx)./scale;
        y = (yd - dy)./scale;
    end
    uv = [fx*x + cx, fy*y + cy];
end

function h = plotCube2D(uv, style, lineWidth)
    E = [1 2; 1 3; 2 4; 3 4; 5 6; 5 7; 6 8; 7 8; 1 5; 2 6; 3 7; 4 8];
    hAll = gobjects(size(E,1),1);
    for k = 1:size(E,1)
        hAll(k) = plot(uv(E(k,:),1), uv(E(k,:),2), style, 'LineWidth', lineWidth);
    end
    h = hAll(1);
end

function J = warpRadialImage(I, K, k1, p1, p2, makeDistorted)
    [h,w,c] = size(I);
    [X,Y] = meshgrid(1:w,1:h);
    fx = K(1,1); fy = K(2,2); cx = K(1,3); cy = K(2,3);
    x = (X-cx)/fx; y = (Y-cy)/fy;
    if makeDistorted
        xd = x; yd = y; xu = xd; yu = yd;
        for n=1:6
            r2 = xu.^2 + yu.^2;
            dx = 2*p1.*xu.*yu + p2.*(r2 + 2*xu.^2);
            dy = p1.*(r2 + 2*yu.^2) + 2*p2.*xu.*yu;
            scale = 1 + k1*r2;
            xu = (xd - dx)./scale;
            yu = (yd - dy)./scale;
        end
        Xs = fx*xu + cx; Ys = fy*yu + cy;
    else
        r2 = x.^2 + y.^2;
        xd = x.*(1+k1*r2) + 2*p1.*x.*y + p2.*(r2+2*x.^2);
        yd = y.*(1+k1*r2) + p1.*(r2+2*y.^2) + 2*p2.*x.*y;
        Xs = fx*xd + cx; Ys = fy*yd + cy;
    end
    J = zeros(size(I));
    for ch=1:c
        J(:,:,ch) = interp2(I(:,:,ch), Xs, Ys, 'linear', 0);
    end
end
