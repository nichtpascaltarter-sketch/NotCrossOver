# called from C++ (engine/src/android/jni.cpp) by name
-keep class local.strata.tablet.engine.Native { *; }
-keep interface local.strata.tablet.engine.OpenListener { *; }
-keep interface local.strata.tablet.engine.AnswerListener { *; }
-keepclassmembers class * implements local.strata.tablet.engine.OpenListener { public void progress(float); }
-keepclassmembers class * implements local.strata.tablet.engine.AnswerListener { public void reading(int, int); public void text(boolean, byte[]); }
# readable stack traces
-keepattributes SourceFile,LineNumberTable
