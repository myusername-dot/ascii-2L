package com.uvideo;

import lombok.extern.slf4j.Slf4j;
import org.jetbrains.annotations.NotNull;
import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.File;
import java.util.*;
import java.util.concurrent.CountDownLatch;
import java.util.logging.Level;
import java.util.logging.Logger;

import static com.uvideo.CharacterSet.*;
import static com.uvideo.MainClass.*;
import static org.opencv.core.CvType.CV_8UC1;
import static org.opencv.core.CvType.CV_8UC3;
import static org.opencv.imgproc.Imgproc.getRotationMatrix2D;
import static org.opencv.imgproc.Imgproc.warpAffine;

@Slf4j
public class ProcessPixelLine implements ProcessLine<Mat> {

    /**
     * DIFF - the difference between the weight of the maximum black pixels of the
     * symbol and the threshold when calculating the match amount. note that
     * when calculating the difference in the ProcessPixelLine::compare class,
     * the DIFF difference is reset 'if (n <= DIFF) continue; sum += n;', since the
     * maximum black pixels of the symbol should not have any weight when calculating
     * the sum, if they match the black pixels of the threshold. also note that any
     * character pixels above the '255-DIFF' will be reset and will not have any
     * weight anyway.
     * SYMBOL_SPACING - additional distance between characters
     * SYMBOL_HORIZONTAL_SHIFT - the offset distance of the symbol when calculating
     * the final coefficient, if the symbol does not have the _dont_move_x and
     * dont_move flags. the result of the calculation will be the smallest sum of
     * the difference obtained from the 3 shifts-SHS +0 and +SHS, respectively.
     * FILL_SPACING - additional distance between fill characters.
     * <p>
     * A fill is a character that is added to an image if there is no character representing
     * the outline at that position and the gray image is below the FILL_DEPTH.
     * The fill characters are placed in the fillNumbersStatic array in the order sorted by
     * file name. They are of two types: FILLING and FILLING_SOLO. FILLING_SOLO are single
     * fill characters, they are distributed by the weight of the gray image pixel:
     * fillNumbers.get((int) ((fillNumbers.size()) * pixel / FILL_DEPTH)).
     * FILLING is when a color range is represented by a set of fill characters. The file name
     * looks like xxx_filling_yy xxx-an immutable value that indicates that the characters
     * belong to the same layer. yy corresponds to the order in the layer 01..02..nn. xxx does
     * not directly indicate the range, only correlates the characters with each other, the
     * order is also determined by sorting by the name of the halyard.
     * fillNumbers.add(n.clone().setIterWithN1N2(numberF, numberL)) - a function that does
     * not change the character order of the same layer in different frames.
     * fillNumbers.add(n.clone().setIterWithN1N2V2(numberF, numberL)) - a function that changes
     * the order in one layer over time.
     * */

    public  static final int DIFF = 115;
    public  static final int SYMBOL_SPACING = 0;
    public  static final int SYMBOL_HORIZONTAL_SHIFT = 1;
    public  static final int FILL_SPACING = 0;

    private static CharacterSet<Mat> symbols;
    private static List<FillRingList> fillSNumbersStatic;
    private final int LINE_NUMBER;
    private final int FRAME_NUMBER;
    private final List<FillRingList> fillSNumbers;
    private final Mat thresh1Line, rgbLine, grayLine, thresh2Line;
    private final Mat dstLine, fillLine;
    private final StringBuffer dstTextLine;
    private final CountDownLatch latch;

    private final byte[] threshBytes;
    private final int    threshCols;

    private enum Move {CENTER, LEFT, UP, RIGHT, DOWN}

    public static int setSymbols(List<File> sImages, List<Integer> chars) throws IllegalArgumentException {
        if (sImages == null || sImages.isEmpty())
            throw new IllegalArgumentException("sImages == null || sImages.size() == 0");

        List<Integer> flags = new ArrayList<>(sImages.size());
        for (File sImage : sImages) {
            String name = sImage.getName();
            if (name.contains("_false")) {
                log.info("set flag -1 " + name);
                flags.add(FLAG_FALSE);
            } else if (name.contains("_dont_move_x")) {
                log.info("set flag 1 " + name);
                flags.add(FLAG_DONT_MOVE_X);
            } else if (name.matches("\\d{3}_filling_\\d{2}\\D*")) {
                int number = Integer.parseInt(name.substring(0, 3));
                log.info("set flag " + (FLAG_FILLING + number) + " " + name);
                flags.add(FLAG_FILLING + number);
            } else if (name.contains("_filling")) {
                log.info("set flag 2 " + name);
                flags.add(FLAG_FILLING_SOLO);
            } else if (name.contains("_dont_move")) {
                log.info("set flag 3 " + name);
                flags.add(FLAG_DONT_MOVE);
            } else if (name.contains("_dont_spin")) {
                log.info("set flag 4 " + name);
                flags.add(FLAG_DONT_SPIN);
            } else flags.add(FLAG_DEFAULT);
        }
        List<Mat> symbols, tempSymbols = new ArrayList<>(sImages.size());
        sImages.forEach(i -> tempSymbols.add(Imgcodecs.imread(i.getAbsolutePath(), CV_8UC1)));

        if (SPIN) {
            symbols = new ArrayList<>(tempSymbols.size() * 3);
            /*Java2DFrameConverter java2dFrameConverter = new Java2DFrameConverter();
            OpenCVFrameConverter.ToOrgOpenCvCoreMat converter = new OpenCVFrameConverter.ToOrgOpenCvCoreMat();

            int count = 0;*/
            for (Mat symbol : tempSymbols) {
                Mat white = new Mat(symbol.rows(), symbol.cols(), CV_8UC1, new Scalar(255));
                Mat invSymbol = new Mat(symbol.rows(), symbol.cols(), CV_8UC1);
                Core.subtract(white, symbol, invSymbol);
                Mat temp = rotate(invSymbol, 8.);
                Mat rLeft = new Mat(symbol.rows(), symbol.cols(), CV_8UC1);
                Core.subtract(white, temp, rLeft);
                temp = rotate(invSymbol, -8.);
                Mat rRight = new Mat(symbol.rows(), symbol.cols(), CV_8UC1);
                Core.subtract(white, temp, rRight);
                /*try {
                    BufferedImage bi = java2dFrameConverter.getBufferedImage(converter.convert(rLeft));
                    ImageIO.write(bi, "png", new File(MainClass.PATCH + "rotated_symbols\\s-" + count + "-l.png"));
                    bi = java2dFrameConverter.getBufferedImage(converter.convert(rRight));
                    ImageIO.write(bi, "png", new File(MainClass.PATCH + "rotated_symbols\\s-" + count + "-r.png"));
                } catch (IOException e) {
                    e.printStackTrace();
                }*/
                symbols.add(symbol);
                symbols.add(rLeft);
                symbols.add(rRight);
                //count++;
            }
        } else symbols = tempSymbols;

        ProcessPixelLine.symbols = new CharacterSet<>(Mat.class, symbols, flags, chars);

        fillSNumbersStatic = new ArrayList<>();
        List<Integer> symbolsFlags = ProcessPixelLine.symbols.getFlags();
        int currentLayerNumber = -1;
        for (int i = 0; i < symbolsFlags.size(); i++) {
            int flag = symbolsFlags.get(i);
            int sNumber = SPIN ? i * 3 : i;
            if (flag == FLAG_FILLING_SOLO) fillSNumbersStatic.add(new FillRingList(
                    new Pair<>(symbols.get(sNumber).cols(), sNumber)));
            else if (flag / FLAG_FILLING == 1) {
                int number = flag % FLAG_FILLING;
                if (currentLayerNumber != number) {
                    fillSNumbersStatic.add(new FillRingList(new Pair<>(symbols.get(sNumber).cols(), sNumber)));
                    currentLayerNumber = number;
                } else fillSNumbersStatic.getLast()
                        .add(new Pair<>(symbols.get(sNumber).cols(), sNumber));
            }
        }

        return symbols.getFirst().rows();
    }

    private static Mat rotate(Mat src, double angle) {
        Mat dst = new Mat(src.rows(), src.cols(), src.type());
        Point pt = new Point(src.cols() / 2., src.rows() / 2.);
        Mat r = getRotationMatrix2D(pt, angle, 1.0);
        warpAffine(src, dst, r, new Size(src.cols(), src.rows()));
        return dst;
    }

    public static CharacterSet<Mat> getSymbols() {
        if (symbols == null)
            throw new NullPointerException("symbols are null, use setSymbols()");
        return symbols;
    }

    private ProcessPixelLine(@NotNull Mat thresh1Line, Mat rgbLine, Mat grayLine, Mat thresh2Line,
                             CountDownLatch latch, int numberF, int numberL, boolean swap) {
        if (symbols == null)
            throw new NullPointerException("symbols are null, use setSymbols()");
        if (/*threshLine.type() != CV_8U || */thresh1Line.rows() != MainClass.SYMBOL_HEIGHT || thresh1Line.cols() < 100)
            throw new IllegalArgumentException("threshLine.rows() != 14 || threshLine.cols() < 100");
        if (COLORED && rgbLine == null) {
            throw new IllegalArgumentException("COLORED && rgbLine == null");
        }

        LINE_NUMBER = numberL;
        FRAME_NUMBER = numberF;
        this.thresh1Line = thresh1Line;
        this.rgbLine = rgbLine;
        this.grayLine = grayLine;
        this.thresh2Line = thresh2Line;
        double bckgrColor = BLACK_BACKGROUND ? 0. : 255.;
        dstLine = new Mat(
                thresh1Line.rows(), thresh1Line.cols(),
                COLORED ? CV_8UC3: CV_8UC1,
                COLORED ? new Scalar(bckgrColor, bckgrColor, bckgrColor) : new Scalar(bckgrColor)
        );
        if (symbols.haveChars()) dstTextLine = new StringBuffer(thresh1Line.cols() / SYMBOL_HEIGHT / 2);
        else dstTextLine = null;
        fillLine = new Mat(
                thresh1Line.rows(), thresh1Line.cols(),
                COLORED ? CV_8UC3: CV_8UC1,
                COLORED ? new Scalar(bckgrColor, bckgrColor, bckgrColor) : new Scalar(bckgrColor)
        );

        fillSNumbers = new ArrayList<>(fillSNumbersStatic.size());
        for (var n : fillSNumbersStatic) {
            try {
                if (swap) fillSNumbers.add(n.clone().setIterWithFLSwap(FRAME_NUMBER, LINE_NUMBER));
                else fillSNumbers.add(n.clone().setIterWithFL(FRAME_NUMBER, LINE_NUMBER));
            } catch (CloneNotSupportedException e) {
                e.printStackTrace();
            }
        }

        // в конструкторе:
        threshCols  = thresh1Line.cols();
        threshBytes = new byte[thresh1Line.rows() * threshCols];
        thresh1Line.get(0, 0, threshBytes);   // ОДИН JNI-вызов на строку

        this.latch = latch;
    }

    public ProcessPixelLine(Mat thresh1Line, CountDownLatch latch) {
        this(thresh1Line, null, null, null, latch, -1, -1, false);
    }

    public ProcessPixelLine(Mat thresh1Line, Mat rgbLine, Mat grayLine, int numberF, int numberL, CountDownLatch latch) {
        this(thresh1Line, rgbLine, grayLine, null, latch, numberF, numberL, false);
    }

    public ProcessPixelLine(Mat thresh1Line, Mat rgbLine, Mat grayLine, Mat thresh2Line, CountDownLatch latch) {
        this(thresh1Line, rgbLine, grayLine, thresh2Line, latch, -1, -1, false);
    }

    private double compare(int pos, byte[] symbol, int symbolRows, int symbolCols,
                           double colsCoefficient, double coefficientCorrection, Move moveH) {
        double diffsSSum = 0, diffsTSum = 0;
        final int tBase = pos;                 // позиция в threshBytes для j=0
        for (int i = 0; i < symbolRows; i++) {
            // индекс сдвига по вертикали внутри символа (как было)
            int si = i;
            if      (moveH == Move.UP   && i != 0)              si = i - 1;
            else if (moveH == Move.DOWN && i != symbolRows - 1) si = i + 1;
            else if (moveH == Move.UP   && i == 0)              si = -1; // маркер "255"
            else if (moveH == Move.DOWN && i == symbolRows - 1) si = -1;

            for (int j = 0; j < symbolCols; j++) {
                double s = (si < 0) ? 255. : (symbol[si * symbolCols + j] & 0xFF);
                double t = threshBytes[i * threshCols + tBase + j] & 0xFF;
                double diff = s - t;
                if (Math.abs(diff) <= DIFF) continue;
                if (diff < 0) diffsSSum -= diff;
                else          diffsTSum += diff;
            }
        }
        return (diffsSSum / coefficientCorrection + diffsTSum) / colsCoefficient;
    }

    private double multi9Compare(int leftPos, byte[] symbol, int symbolRows, int symbolCols, double c, double cCr, int flag) {
        // Center
        double diff, bestC = compare(leftPos + SYMBOL_HORIZONTAL_SHIFT, symbol, symbolRows, symbolCols, c, cCr, Move.CENTER);
        if (flag == FLAG_DONT_MOVE) return bestC;
        diff = compare(leftPos + SYMBOL_HORIZONTAL_SHIFT, symbol, symbolRows, symbolCols, c, cCr, Move.UP);
        if (bestC > diff) bestC = diff;
        diff = compare(leftPos + SYMBOL_HORIZONTAL_SHIFT, symbol, symbolRows, symbolCols, c, cCr, Move.DOWN);
        if (bestC > diff) bestC = diff;
        //if (bestC < 50) return 0;
        if (flag != FLAG_DONT_MOVE_X) {
            // Left
            diff = compare(leftPos, symbol, symbolRows, symbolCols, c, cCr, Move.CENTER);
            if (bestC > diff) bestC = diff;
            diff = compare(leftPos, symbol, symbolRows, symbolCols, c, cCr, Move.UP);
            if (bestC > diff) bestC = diff;
            diff = compare(leftPos, symbol, symbolRows, symbolCols, c, cCr, Move.DOWN);
            if (bestC > diff) bestC = diff;
            //if (bestC < 50) return 0;
            // Right
            diff = compare(leftPos + SYMBOL_HORIZONTAL_SHIFT * 2, symbol, symbolRows, symbolCols, c, cCr, Move.CENTER);
            if (bestC > diff) bestC = diff;
            diff = compare(leftPos + SYMBOL_HORIZONTAL_SHIFT * 2, symbol, symbolRows, symbolCols, c, cCr, Move.UP);
            if (bestC > diff) bestC = diff;
            diff = compare(leftPos + SYMBOL_HORIZONTAL_SHIFT * 2, symbol, symbolRows, symbolCols, c, cCr, Move.DOWN);
            if (bestC > diff) bestC = diff;
            //if (bestC < 50) return 0;
        }

        return bestC;
    }

    private int sSelect(int pos) {
        int width = thresh1Line.cols() - pos;
        if (width < 8) return -1;
        final int spacePosNumber = 0;
        int best = -1;
        double bestC = Double.MAX_VALUE;

        for (int i = 0; i < symbols.size(); i++) {
            if (!symbols.isValid(i)) continue;
            Mat symbol = symbols.get(i);
            int symbolRows = symbol.rows();
            int symbolCols = symbol.cols();
            if (width - symbolCols <= SYMBOL_HORIZONTAL_SHIFT + 1) continue;

            byte[] symbolByte = symbols.getPixels(i);

            if (i == spacePosNumber) {
                double diff = compare(pos, symbolByte, symbolRows, symbolCols, symbols.getCoefficient(i), symbols.getCorrection(i), Move.CENTER);
                if (diff < 500) return i;
                bestC = diff;
                best = i;
                if (SPIN) i += 2;
                continue;
            }

            int flag = symbols.getFlag(i);
            if (SPIN && i % 3 != 0 && (flag == FLAG_DONT_SPIN || flag == FLAG_DONT_MOVE)) continue;

            double diff = multi9Compare(pos - SYMBOL_HORIZONTAL_SHIFT, symbolByte, symbolRows, symbolCols, symbols.getCoefficient(i), symbols.getCorrection(i), flag);
            if (diff == 0) return i;
            if (bestC > diff) {
                bestC = diff;
                best = i;
            }
        }

        return best;
    }

    private void addPixSymbol(Mat symbol, int pos, boolean isFilling) {
        if (BLACK_BACKGROUND) {
            Mat temp = new Mat(
                    symbol.rows(), symbol.cols(),
                    CV_8UC1
            );
            Core.subtract(new Mat(
                    symbol.rows(), symbol.cols(),
                    CV_8UC1,
                    new Scalar(255.)
            ), symbol, temp);
            symbol = temp;
        }
        if (COLORED) {
            final int rows = symbol.rows();
            final int cols = symbol.cols();
            final int symbolPixels = rows * cols;

            // ---- 1. Строим серую маску глифа (один Mat, без лишних аллокаций) ----
            Mat mask = new Mat(rows, cols, CV_8UC3);
            // Батчевое чтение символа: один JNI-вызов вместо rows*cols
            byte[] symBytes = new byte[symbolPixels];
            symbol.get(0, 0, symBytes);

            // Заполняем маску серым (R=G=B=sPix) — как и раньше, но без put() на пиксель
            byte[] maskBytes = new byte[symbolPixels * 3];
            for (int k = 0; k < symbolPixels; k++) {
                byte v = symBytes[k];
                maskBytes[k * 3]     = v;
                maskBytes[k * 3 + 1] = v;
                maskBytes[k * 3 + 2] = v;
            }
            mask.put(0, 0, maskBytes);

            if (isFilling) {
                // ---- 2. Взвешенное среднее по маске глифа (сохраняет оттенок) ----
                // Вес пикселя = вклад глифа в итоговое смешение:
                //   BLACK_BACKGROUND: result = color AND mask  -> вес = 255 - sPix (чёрные пиксели "пропускают" цвет)
                //   !BLACK_BACKGROUND: result = color OR mask  -> вес = sPix       (белые пиксели "пропускают" цвет)
                // Дополнительно: пространственное затухание к краям (центр символа важнее).
                final double cx = cols / 2.;
                final double cy = rows / 2.;
                final double sigma2 = 2.0 * (Math.max(rows, cols) / 2.5) * (Math.max(rows, cols) / 2.5);

                // Батчевое чтение RGB-фрагмента кадра (один JNI-вызов)
                // ВАЖНО: rgbLine в порядке BGR (OpenCV-конвенция для grabbedImage).
                // Если у вас RGB — поменяйте индексы каналов ниже (см. комментарий в конце).
                byte[] rgbBytes = new byte[rows * cols * 3];
                rgbLine.submat(new Rect(pos, 0, cols, rows)).get(0, 0, rgbBytes);
                // (submat — view; get копирует в массив, view можно не release)

                double sumW = 0., sumB = 0., sumG = 0., sumR = 0.;
                for (int i = 0; i < rows; i++) {
                    for (int j = 0; j < cols; j++) {
                        int idx = i * cols + j;
                        double sPix = symBytes[idx] & 0xFF;
                        double w = BLACK_BACKGROUND ? (255. - sPix) : sPix;
                        if (w <= 0.) continue;
                        // пространственный вес (гаусс)
                        double dx = j - cx, dy = i - cy;
                        w *= Math.exp(-(dx * dx + dy * dy) / sigma2);
                        if (w < 1e-6) continue;

                        int rgb = idx * 3;
                        sumB += (rgbBytes[rgb]     & 0xFF) * w;
                        sumG += (rgbBytes[rgb + 1] & 0xFF) * w;
                        sumR += (rgbBytes[rgb + 2] & 0xFF) * w;
                        sumW += w;
                    }
                }

                double b, g, r;
                if (sumW > 0.) {
                    b = sumB / sumW;
                    g = sumG / sumW;
                    r = sumR / sumW;
                } else {
                    // глиф целиком "прозрачный" (не должно случаться, но на всякий случай)
                    b = g = r = BLACK_BACKGROUND ? 0. : 255.;
                }

                // ---- 3. Мультипликативный подъём тёмных цветов с сохранением оттенка ----
                // Вместо аддитивного +50, которое "выцветает" и искажает R:G:B.
                final double MIN_VISIBLE = 60.;
                double max = Math.max(r, Math.max(g, b));
                if (max > 0. && max < MIN_VISIBLE) {
                    double k = MIN_VISIBLE / max;
                    r *= k; g *= k; b *= k;
                }
                // clamp (после умножения может выйти за 255)
                r = Math.min(255., r);
                g = Math.min(255., g);
                b = Math.min(255., b);

                // ---- 4. Смешиваем цвет с маской глифа ----
                // Вместо bitwise_and/or (которые "рвут" антиалиасинг) — alpha-blend:
                //   BLACK_BACKGROUND: out = color * (sPix/255)          (глиф "проявляет" цвет из чёрного)
                //   !BLACK_BACKGROUND: out = color*(1-sPix/255) + 255*(sPix/255)  (глиф — белый на цветном фоне)
                Mat colorMask = new Mat(rows, cols, CV_8UC3, new Scalar(b, g, r));
                Mat blended = new Mat(rows, cols, CV_8UC3);

                if (BLACK_BACKGROUND) {
                    // out = colorMask * (mask/255)
                    Core.multiply(colorMask, mask, blended, 1. / 255.);
                } else {
                    // out = colorMask*(1 - m/255) + 255*(m/255)
                    Mat inv = new Mat(rows, cols, CV_8UC3);
                    Core.bitwise_not(mask, inv);
                    Core.multiply(colorMask, inv, blended, 1. / 255.);
                    // добавляем белый вклад глифа: 255 * (m/255) = m
                    Core.add(blended, mask, blended);
                }

                symbol = blended;
                // освобождаем нативные ресурсы (важно: Mat — нативный ресурс!)
                colorMask.release();
            } else {
                // контурные символы — как раньше, серые
                symbol = mask;
            }
        }
        if (SPLIT_FILL && isFilling)
            symbol.copyTo(fillLine.submat(new Rect(pos, 0, symbol.cols(), symbol.rows())));
        else
            symbol.copyTo(dstLine.submat(new Rect(pos, 0, symbol.cols(), symbol.rows())));
    }

    @Override
    public void run() {
        final Random random = new Random(FRAME_NUMBER + LINE_NUMBER);
        int widthPix = thresh1Line.cols();
        int posPix = 5, maxPosPix = widthPix - 5, spaceSize = symbols.get(0).cols();
        final int spaceNumber = 0;

        // waitNextSpace - if the fill symbol is wide enough relative to the space, we can't put it right away,
        // as it may get on the future main contour symbol. instead, we go through two circles of the loop, if
        // on the second circle again a space falls out of the main contour, and the background again meets the
        // fill requirement (pixel < FILL_DEPTH), we move back and put a wide character.
        boolean isFillChar, waitNextSpace = false;
        while (posPix < maxPosPix) {
            isFillChar = false;
            int sNumber = sSelect(posPix);
            if (sNumber == -1) break;

            Mat symbol = symbols.getWithInc(sNumber);

            if (grayLine != null && sNumber == spaceNumber) {
                // checking the gray pixel behind the symbol
                double pixel = grayLine.get(grayLine.rows() / 2, posPix + symbol.cols() / 2)[0];
                // if there is a second thresh, make sure that there is no dark pixel on it
                if (pixel < FILL_DEPTH && !fillSNumbers.isEmpty() && (thresh2Line == null ||
                        thresh2Line.get(thresh2Line.rows() / 2, posPix + symbol.cols() / 2)[0] < 200.)) {
                    // move to the previous position and put a wide symbol
                    if (waitNextSpace) posPix -= spaceSize;
                    // we select the fill according to the brightness of the pixel
                    Pair<Integer, Integer> shiftPAndSNumber = fillSNumbers
                            .get((int) ((fillSNumbers.size()) * pixel / FILL_DEPTH)).next(posPix);
                    sNumber = shiftPAndSNumber.b;
                    symbol = symbols.get(sNumber);

                    if (!waitNextSpace && symbol.cols() > Math.ceil(spaceSize * 1.5)) {
                        // we will use the wide character in the next step, if the main character is again a space
                        waitNextSpace = true;
                        // in the meantime, we assign the character as a space
                        sNumber = spaceNumber; //!!
                        symbol = symbols.get(sNumber);
                    } else {// the alignment is applied when we put the fill symbol
                        posPix += shiftPAndSNumber.a; // if FILL_ALIGNMENT is disabled, this value is always 0
                    }

                    if (widthPix - posPix - symbol.cols() < 2) break;
                    isFillChar = true;
                } else waitNextSpace = false;

            } else waitNextSpace = false;

            Optional<Integer> cpOp = symbols.getCodePoint(sNumber);
            String cpString = null;
            Integer cp = null;
            if (cpOp.isPresent()) {
                cp = cpOp.get();
                cpString = Arrays.toString(Character.toChars(cp));
                //if (cpString.equals('0')) cpString = (char) (random.nextInt(8) + 50);
                // writing a text character
                if (dstTextLine != null) {
                    // it will work in the second round, just before waitNextSpace becomes false
                    if (sNumber != spaceNumber && waitNextSpace)
                        dstTextLine.deleteCharAt(dstTextLine.length() - 1); // remove the extra space
                    // code point!
                    dstTextLine.appendCodePoint(cp);
                }
            }

            // printing a pixel character
            // the pixel line is filled with white or black pixels by default
            if (sNumber != spaceNumber) {
                if (cpString != null && cpString.equals("0")) {
                    cp = String.valueOf(random.nextInt(8) + 50).codePointAt(0);
                    if (symbols.getByCodePoint(cp) != null)
                        symbol = symbols.getByCodePoint(cp);
                }
                addPixSymbol(symbol, posPix, isFillChar);
                posPix += SYMBOL_SPACING;
                waitNextSpace = false;
            }

            posPix += symbol.cols();
        }

        latch.countDown();
    }

    @Override
    public Mat getResult() {
        return dstLine;
    }

    @Override
    public Mat getFill() {
        return fillLine;
    }

    @Override
    public String getTextResult() {
        if (dstTextLine != null) return dstTextLine.toString();
        else return "";
    }

    public List<FillRingList> getFillSNumbers() {
        return fillSNumbers;
    }
}
