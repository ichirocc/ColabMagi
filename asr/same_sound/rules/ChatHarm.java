import java.util.*;import java.util.regex.*;import java.nio.file.*;
public class C{
public static void main(String[] a)throws Exception{
List<Pattern> F=new ArrayList<>();List<String> FT=new ArrayList<>();
for(String l:Files.readAllLines(Path.of(a[0]))){if(l.isEmpty()||l.startsWith("#"))continue;String[] f=l.split("\t",-1);if(f.length!=2)continue;try{F.add(Pattern.compile(f[0]));FT.add(f[1]);}catch(RuntimeException e){}}
List<Object[]> R=new ArrayList<>();for(String l:Files.readAllLines(Path.of(a[1]))){if(l.isEmpty()||l.startsWith("#"))continue;String[] f=l.split("\t",-1);if(f.length!=3)continue;try{R.add(new Object[]{Pattern.compile(f[0]),Pattern.compile(f[1]),f[2]});}catch(RuntimeException e){}}
boolean concat=a[2].equals("concat");
for(String path:Arrays.copyOfRange(a,3,a.length))for(String l:Files.readAllLines(Path.of(path))){String[] p=l.split("\t",-1);if(p.length<5)continue;
 String t=p[3],o=t;for(int i=0;i<F.size();i++){try{o=F.get(i).matcher(o).replaceAll(FT.get(i));}catch(RuntimeException e){}}
 String b=p[2];
 for(Object[] r:R){Pattern c=(Pattern)r[0];boolean hit=concat?c.matcher(b+"\n"+o).find():(c.matcher(o).find()||c.matcher(b).find());if(!hit)continue;try{o=((Pattern)r[1]).matcher(o).replaceAll((String)r[2]);}catch(RuntimeException e){}}
 if(!o.equals(t))System.out.println(p[0]+"\t"+t+"\t"+o+"\t"+p[4]);}}}
