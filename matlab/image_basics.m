%% Colour, geometry and filtering
% Use the original local input if supplied. The public example uses my cup.
here = fileparts(mfilename('fullpath'));
inputPath = fullfile(here, 'Zoro.jpeg');
if ~isfile(inputPath)
    inputPath = fullfile(here, 'photometric_frames', 'Light_left.jpg');
end
image = imread(inputPath);
figure;
imshow(image);
title('Real Image')
%% Convert the image to grayscale and HSV
grayImage = rgb2gray(image);
hsvImage = rgb2hsv(image);
figure;
imshow(grayImage);
title('Grayscale Image');
figure;
imshow(hsvImage);
title('HSV Image');
%% Binarization
threshold = 0.7;
binary = grayImage>threshold*255;
figure;
imshow(binary);
title('Binary Image');
%% Translation
tx = 40;
ty = 60;
T = [1 0 0; 0 1 0; tx ty 1];
translated = imtranslate(image,[tx,ty]);
figure;
imshow(translated);
title('Translated image')
%% Rotation
angle = 60;
rotated = imrotate(image,angle);
figure;
imshow(rotated);
title("Rotated Image");
%% Mean Filter
m3 = imfilter(grayImage, fspecial("average",3));
m7 = imfilter(grayImage, fspecial("average",7));
figure;
imshow(m3);
title('Mean Filter 3x3');
figure;
imshow(m7);
title('Mean Filter 7x7');
%% Gaussian Filter
G1 = imgaussfilt(grayImage,1);
G3 = imgaussfilt(grayImage,3);
figure;
imshow(G1); title('Gaussian sigma=1');
figure;
imshow(G3); title('Gaussian sigma=3');
%% Canny edge detection
E1 = edge(grayImage,'canny',[0.1 0.2]);
E2 = edge(grayImage,'canny',[0.4 0.6]);
figure;
imshow(E1);
title('Canny Low Threshold');
figure;
imshow(E2);
title('Canny High Threshold');

%% Load Pepper
if isempty(which('peppers.png'))
    warning('Install the MATLAB peppers.png sample to run the intensity exercise.');
    return;
end
pepper = imread('peppers.png');
figure;
imshow(pepper);
[height, width, channels] = size(pepper);
fprintf('Sample size: %d x %d, %d channels\n', width, height, channels);

%% To grayscale
peppergray=rgb2gray(pepper);
figure;
imshow(peppergray);

%% Intensity
range = [255 128 64 32 16 8];
for n = range
    reduced = uint8(double(peppergray)/255*n);
    figure;
    imshow(reduced);
    title(['Intensity Range 0 to', num2str(n)]);
end
%% Histogram Equalization
H = histeq(peppergray);
figure;
imshow(peppergray);
title('Original Grayscale');
figure;
imshow(H);
title('Histogram Equalization');
