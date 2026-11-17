// SPDX-License-Identifier: GPL-3.0-only
import android.os.SystemClock;
import android.view.InputDevice;
import android.view.InputEvent;
import android.view.MotionEvent;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.lang.reflect.Method;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

public final class TataHuntTouch {
    private static final int SECOND_POINTER = 1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT;
    private final Object manager;
    private final Method inject;
    private final MotionEvent.PointerProperties[] pointers = new MotionEvent.PointerProperties[2];
    private final MotionEvent.PointerCoords[] positions = new MotionEvent.PointerCoords[2];
    private long downTime;
    private boolean held;
    private boolean twoPointers;

    private TataHuntTouch() throws ReflectiveOperationException {
        Class<?> type;
        try {
            type = Class.forName("android.hardware.input.InputManagerGlobal");
        } catch (ClassNotFoundException olderAndroid) {
            type = Class.forName("android.hardware.input.InputManager");
        }
        manager = type.getMethod("getInstance").invoke(null);
        inject = type.getMethod("injectInputEvent", InputEvent.class, int.class);
        for (int i = 0; i < 2; i++) {
            pointers[i] = new MotionEvent.PointerProperties();
            pointers[i].id = i;
            pointers[i].toolType = MotionEvent.TOOL_TYPE_FINGER;
            positions[i] = new MotionEvent.PointerCoords();
            positions[i].size = 1;
        }
    }

    private void send(int action, int count) throws ReflectiveOperationException, IOException {
        MotionEvent event = MotionEvent.obtain(downTime, SystemClock.uptimeMillis(), action, count,
            pointers, positions, 0, 0, 1, 1, 0, 0, InputDevice.SOURCE_TOUCHSCREEN, 0);
        try {
            if (!Boolean.TRUE.equals(inject.invoke(manager, event, 1))) {
                throw new IOException("Android rejected touch input");
            }
        } finally {
            event.recycle();
        }
    }

    private void run() throws Exception {
        LinkedBlockingQueue<String> commands = new LinkedBlockingQueue<>();
        Thread reader = new Thread(() -> {
            try (BufferedReader input = new BufferedReader(new InputStreamReader(System.in))) {
                for (String line; (line = input.readLine()) != null; ) {
                    commands.add(line);
                }
            } catch (IOException disconnected) {
                // Losing the ADB pipe releases the held pointer in the event loop.
            } finally {
                commands.add("");
            }
        });
        reader.setDaemon(true);
        reader.start();
        try {
            String line;
            while ((line = commands.poll(2, TimeUnit.SECONDS)) != null && !line.isEmpty()) {
                String[] fields = line.split(" ");
                String action = fields[0];
                int index = action.equals("TAP") ? 1 : 0;
                positions[index].x = Integer.parseInt(fields[1]);
                positions[index].y = Integer.parseInt(fields[2]);
                positions[index].pressure = 1;
                if (action.equals("DOWN") && !held) {
                    downTime = SystemClock.uptimeMillis();
                    held = true;
                    send(MotionEvent.ACTION_DOWN, 1);
                } else if (action.equals("MOVE") && held) {
                    send(MotionEvent.ACTION_MOVE, 1);
                } else if (action.equals("TAP") && held) {
                    twoPointers = true;
                    send(MotionEvent.ACTION_POINTER_DOWN | SECOND_POINTER, 2);
                    SystemClock.sleep(35);
                    positions[1].pressure = 0;
                    send(MotionEvent.ACTION_POINTER_UP | SECOND_POINTER, 2);
                    twoPointers = false;
                } else {
                    throw new IOException("Invalid touch command");
                }
            }
        } finally {
            if (held) {
                positions[0].pressure = 0;
                send(twoPointers ? MotionEvent.ACTION_CANCEL : MotionEvent.ACTION_UP, twoPointers ? 2 : 1);
            }
        }
    }

    public static void main(String[] args) throws Exception {
        TataHuntTouch touch = new TataHuntTouch();
        if (args.length == 1 && "--check".equals(args[0])) {
            System.out.println("touch-ready");
        } else {
            touch.run();
        }
        System.exit(0);
    }
}
